"""Keep scores of the models, which add up over many days."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timedelta
from functools import cache
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from wx_models import asos, models, mrms
from wx_models.files import save
from wx_models.verify import GridMatcher, count_types

FILE = "scores.jsonl"
TIME = "%Y%m%d_%H"
SUMMARY_DAYS = 30
# Amounts are for the end of each forecast, so that long and short ones cover the same hours.
PERIOD_HOURS = 6
THRESHOLDS = (0.01, 0.1, 0.5, 1)  # inches
# Both models and MRMS are averaged to the same boxes, so that none gains from a finer grid.
BOX = 0.25  # degrees
SOUTH, WEST, ROWS, COLUMNS = 24, -125, 104, 236
# A forecast is compared with what fell within 2 boxes, which is about 40 miles.
NEIGHBORHOOD = 5
COLORADO = (37, 41, -109.05, -102.05)  # south, north, west, east
WORKERS = 4


def _in_colorado(lats, lons) -> np.ndarray:
    south, north, west, east = COLORADO
    return (lats >= south) & (lats <= north) & (lons >= west) & (lons <= east)


@cache
def regions() -> dict[str, np.ndarray]:
    """Return which boxes are on land in the lower 48 states, and in Colorado."""
    import shapely
    from cartopy.io import shapereader

    lons, lats = np.meshgrid(
        WEST + BOX * (np.arange(COLUMNS) + 0.5), SOUTH + BOX * (np.arange(ROWS) + 0.5)
    )
    path = shapereader.natural_earth("50m", "cultural", "admin_1_states_provinces_lakes")
    states = [
        record.geometry
        for record in shapereader.Reader(path).records()
        if record.attributes["iso_a2"] == "US"
    ]
    land = shapely.contains_xy(shapely.union_all(states), lons, lats)
    return {"us": land, "colorado": land & _in_colorado(lats, lons)}


def to_boxes(lats: np.ndarray, lons: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Average a field to the boxes. Boxes with a missing value or no points are missing."""
    row = np.floor((lats - SOUTH) / BOX).astype(int)
    column = np.floor((lons - WEST) / BOX).astype(int)
    inside = (row >= 0) & (row < ROWS) & (column >= 0) & (column < COLUMNS)
    box = row[inside] * COLUMNS + column[inside]
    count = np.bincount(box, minlength=ROWS * COLUMNS)
    total = np.bincount(box, weights=values[inside], minlength=ROWS * COLUMNS)
    mean = np.divide(total, count, out=np.full(count.size, np.nan), where=count > 0)
    return mean.reshape(ROWS, COLUMNS)


def score_amounts(
    forecast: np.ndarray, observed: np.ndarray, masks: dict[str, np.ndarray]
) -> dict[str, dict]:
    """Return sums for each region that can be added to those of other times.

    *error* and *worst* give the fractions skill score, 1 - error / worst. It compares the
    share of the neighborhood that gets an amount, so that a near miss counts as partly right.
    """
    known = masks["us"] & np.isfinite(forecast) & np.isfinite(observed)
    area = np.cos(np.radians(SOUTH + BOX * (np.arange(ROWS) + 0.5)))[:, None] * known
    nearby = uniform_filter(known.astype(float), NEIGHBORHOOD, mode="constant")
    # Boxes far from any known one hold only rounding errors, and are not used.
    nearby = np.where(known, nearby, 1)
    wet, shares = {}, {}
    for name, field in (("forecast", forecast), ("observed", observed)):
        for limit in THRESHOLDS:
            wet[name, limit] = known & (np.nan_to_num(field) >= limit)
            near = uniform_filter(wet[name, limit].astype(float), NEIGHBORHOOD, mode="constant")
            shares[name, limit] = near / nearby

    def total(values: np.ndarray, mask: np.ndarray) -> float:
        return round(float((np.nan_to_num(values) * area)[mask].sum()), 4)

    return {
        region: {
            "forecast": total(forecast, mask),
            "observed": total(observed, mask),
            "levels": [
                {
                    "error": total((shares["forecast", x] - shares["observed", x]) ** 2, mask),
                    "worst": total(shares["forecast", x] ** 2 + shares["observed", x] ** 2, mask),
                    "forecast": int(wet["forecast", x][mask].sum()),
                    "observed": int(wet["observed", x][mask].sum()),
                }
                for x in THRESHOLDS
            ],
        }
        for region, mask in masks.items()
    }


def cases(model: str, valid: datetime, lengths: Iterable[int]) -> list[tuple[str, int]]:
    """List what a model can be scored on at one time: amounts or types, and how far ahead."""
    return [("amounts", fxx) for fxx in lengths if models.lead(model, valid, fxx)] + [
        ("types", fxx) for fxx in lengths if models.MODELS[model].has(valid, fxx)
    ]


def _key(record: dict) -> tuple:
    return record["model"], record["valid"], record["kind"], record["fxx"]


def _score(
    model: str, valid: datetime, todo: list[tuple[str, int]], data: Path
) -> tuple[list[dict], list[str]]:
    """Return a record for each case and region, and what went wrong."""
    records, problems, observed = [], [], {}
    matcher = stations = None
    for kind, fxx in todo:
        try:
            if kind == "amounts":
                hours = min(fxx, PERIOD_HOURS)
                if hours not in observed:
                    lats, lons, amount = mrms.read_accum(valid, hours, data)
                    lons, lats = np.meshgrid(lons, lats)
                    observed[hours] = to_boxes(lats, lons, amount)
                field = to_boxes(*models.read_accum(model, valid, hours, data, fxx))
                found = score_amounts(field, observed[hours], regions())
            else:
                lats, lons, flags = models.read_ptype(model, valid, fxx, data)
                if stations is None:
                    stations = asos.read(valid, data)
                    matcher = GridMatcher(lats, lons, models.MODELS[model].match_km)
                nearby = stations[_in_colorado(stations["lat"], stations["lon"])]
                found = {
                    region: {"counts": count_types(flags, matcher, chosen).tolist()}
                    for region, chosen in (("us", stations), ("colorado", nearby))
                }
        except (OSError, RuntimeError, ValueError) as error:
            problems.append(f"{model} {kind} at {fxx} h for {valid:{TIME}}z: {error}")
            continue
        key = {"model": model, "valid": f"{valid:{TIME}}", "kind": kind, "fxx": fxx}
        records += [{**key, "region": region, **values} for region, values in found.items()]
    return records, problems


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def update(times: Iterable[datetime], lengths: Iterable[int], data: Path, path: Path) -> bool:
    """Score every forecast for some times that was not scored yet, and add them to a file.

    The maps' data must be there. What else is needed is downloaded.
    """
    records = read(path)
    known = {_key(record) for record in records}
    jobs = []
    for valid in times:
        for model in models.MODELS:
            todo = [
                (kind, fxx)
                for kind, fxx in cases(model, valid, lengths)
                if (model, f"{valid:{TIME}}", kind, fxx) not in known
            ]
            if todo:
                jobs.append((model, valid, todo))

    def download(job: tuple) -> None:
        kind, *rest = job
        try:
            {"mrms": mrms.download_accum, "amounts": models.download_accum}[kind](*rest)
        except (OSError, RuntimeError, ValueError):
            pass  # reported when it is read

    hours = {(valid, min(fxx, PERIOD_HOURS)) for _, valid, todo in jobs for _, fxx in todo}
    wanted = [("mrms", valid, length, data) for valid, length in sorted(hours)]
    wanted += [
        ("amounts", model, valid, min(fxx, PERIOD_HOURS), data, fxx)
        for model, valid, todo in jobs
        for kind, fxx in todo
        if kind == "amounts"
    ]
    problems = []
    if jobs:
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(download, wanted))
        regions()  # may download the outlines, once
        with ProcessPoolExecutor(min(WORKERS, len(jobs))) as pool:
            for future in [pool.submit(_score, *job, data) for job in jobs]:
                new, wrong = future.result()
                records += new
                problems += wrong
        save(path, "".join(f"{json.dumps(record)}\n" for record in records).encode())
    for problem in problems:
        print(f"Not scored: {problem}", file=sys.stderr)
    return not problems


def _add(first, second):
    """Add up numbers in dictionaries and lists of the same shape."""
    if isinstance(first, dict):
        return {key: _add(first[key], second[key]) for key in first}
    if isinstance(first, list):
        return [_add(*pair) for pair in zip(first, second)]
    return round(first + second, 4)


def summarize(path: Path, days: int = SUMMARY_DAYS) -> dict | None:
    """Add up the latest scores for each region, model and forecast length.

    At lengths that both models have, only times with scores for both count, so that
    neither gets easier weather.
    """
    records = read(path)
    if not records:
        return None
    last = datetime.strptime(max(record["valid"] for record in records), TIME)
    first = f"{last - timedelta(days=days):{TIME}}"
    records = [record for record in records if record["valid"] > first]
    have = {}
    for record in records:
        case = have.setdefault((record["kind"], record["fxx"]), {})
        case.setdefault(record["model"], set()).add(record["valid"])
    sums = {"amounts": {}, "types": {}}
    for record in records:
        fair = set.intersection(*have[record["kind"], record["fxx"]].values())
        if record["valid"] not in fair:
            continue
        values = {name: record[name] for name in ("forecast", "observed", "levels", "counts")
                  if name in record}  # fmt: skip
        values["times"] = 1
        by_length = (
            sums[record["kind"]]
            .setdefault(record["region"], {})
            .setdefault(record["model"], {})
        )
        fxx = record["fxx"]
        by_length[fxx] = _add(by_length[fxx], values) if fxx in by_length else values
    valids = sorted({record["valid"] for record in records})
    return {
        "first": valids[0],
        "last": valids[-1],
        "times": len(valids),
        "thresholds": THRESHOLDS,
        **sums,
    }
