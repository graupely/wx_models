"""Weather balloon soundings from the National Weather Service, up to 400 mb."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from functools import cache
from importlib.resources import files
from pathlib import Path

import pandas as pd

from wx_models import web
from wx_models.files import existing, save

LIST_URL = "https://api.weather.gov/products"
HEADERS = {"User-Agent": "wx-models"}  # the service refuses requests without one
LAUNCH_HOURS = (0, 12)  # UTC, when every site launches. A few launch extra ones at other hours.
TOP = 400  # mb
MANDATORY = {"92": 925, "85": 850, "70": 700, "50": 500, "40": 400}
WORKERS = 8

_HEAD = re.compile(r"\bTT(AA|BB) +(\d\d)(\d\d)\S +(\d{5})\b")


def _path(data: Path, valid: datetime) -> Path:
    return data / f"balloons_{valid:%Y%m%d_%H}z_reports.json"


@cache
def sites() -> pd.DataFrame:
    """Return the launch sites in the lower 48 states, by their WMO number."""
    return pd.read_csv(files("wx_models") / "balloon_sites.csv", dtype={"wmo": str}).set_index("wmo")


def _get(url: str, **options) -> dict:
    response = web.get(url, headers=HEADERS, timeout=60, **options)
    response.raise_for_status()
    return response.json()


def download(valid: datetime, data: Path) -> Path:
    """Save the coded reports of one time. The service keeps about 14 days of them.

    Some come in late, so new ones are looked for each time. Those already saved are kept.
    """
    path = _path(data, valid)
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    products = []
    for kind in ("MAN", "SGL"):  # mandatory and significant levels
        window = {
            "type": kind,
            "start": f"{valid - timedelta(minutes=75):%Y-%m-%dT%H:%M:%SZ}",
            "end": f"{valid + timedelta(minutes=100):%Y-%m-%dT%H:%M:%SZ}",
            "limit": 500,
        }
        products += _get(LIST_URL, params=window)["@graph"]
    new = [product for product in products if product["id"] not in saved]
    with ThreadPoolExecutor(WORKERS) as pool:
        found = pool.map(lambda product: _get(f"{LIST_URL}/{product['id']}"), new)
        for product, report in zip(new, found, strict=True):
            saved[product["id"]] = [product["issuanceTime"], report["productText"]]
    if valid.hour in LAUNCH_HOURS and not saved:
        raise ValueError(f"There are no balloon soundings for {valid:%Y-%m-%d %H} UTC")
    return save(path, json.dumps(saved).encode())


def _air(group: str) -> tuple[float, float] | None:
    """Return temperature and dewpoint in Celsius from a TTTDD group."""
    if not re.fullmatch(r"\d{5}", group):
        return None
    tenths, spread = int(group[:3]), int(group[3:])
    celsius = tenths / (-10 if tenths % 2 else 10)  # an odd last digit means below zero
    return celsius, celsius - (spread / 10 if spread <= 50 else spread - 50)


def _pressure(group: str) -> int:
    return int(group) + (1000 if int(group) < 100 else 0)


def _levels(part: str, groups: list[str]) -> Iterator[tuple[int, tuple[float, float] | None]]:
    """Yield pressure, then temperature and dewpoint, from the ground up."""
    if part == "BB":
        pairs = zip(groups[::2], groups[1::2], strict=False)
        for place, (level, air) in enumerate(pairs):
            # Levels are numbered 00 at the ground, then 11 to 99, and 11 again.
            number = f"{(place - 1) % 9 + 1}" * 2 if place else "00"
            if not re.fullmatch(rf"{number}\d{{3}}", level):
                return
            yield _pressure(level[2:]), _air(air)
        return
    # Each level has its height, its temperature and its wind.
    for level, air in zip(groups[::3], groups[1::3], strict=False):
        if re.fullmatch(r"99\d{3}", level):
            yield _pressure(level[2:]), _air(air)
        elif level[:2] in MANDATORY:
            yield MANDATORY[level[:2]], _air(air)
        elif level[:2] != "00":
            return


def read(valid: datetime, data: Path) -> dict[str, pd.DataFrame]:
    """Return pressure in mb, temperature and dewpoint in Celsius for each site's WMO number."""
    parts = {}
    saved = json.loads(existing(_path(data, valid)).read_text(encoding="utf-8"))
    # Oldest first, so that corrections come last.
    for _, text in sorted(saved.values(), key=lambda report: report[0]):
        head = _HEAD.search(text)
        if not head:
            continue
        part, day, hour, site = head.groups()
        when = int(day) - 50 if int(day) > 50 else int(day), int(hour)  # 50 is added for knots
        # Some offices code the hour of the launch, which is up to an hour before.
        times = [valid + timedelta(hours=h) for h in (-1, 0, 1)]
        if site not in sites().index or when not in [(t.day, t.hour) for t in times]:
            continue
        # The levels end at the wind section, or at the end of the report.
        body = re.split(r"\s(?:21212|31313|51515)\b|=", text[head.end() :])[0]
        levels = dict(_levels(part, body.split()))
        # A first report can be cut short. Of equally long ones, the last is the correction.
        if len(levels) >= len(parts.get((site, part), {})):
            parts[site, part] = levels

    found = {}
    for site in sorted({site for site, _ in parts}):
        levels = parts.get((site, "AA"), {}) | parts.get((site, "BB"), {})
        ground = max(parts.get((site, "BB")) or [0])
        rows = [
            (pressure, *air)
            for pressure, air in sorted(levels.items(), reverse=True)
            if air and TOP <= pressure <= ground
        ]
        if len(rows) > 5 and rows[0][0] == ground:
            found[site] = pd.DataFrame(rows, columns=["pressure", "temp", "dew"])
    return found
