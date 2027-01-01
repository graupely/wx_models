"""Hourly forecasts and observations at one airport."""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import eccodes

from wx_models import models, web
from wx_models.files import save

INFO_URL = "https://aviationweather.gov/api/data/stationinfo"
METAR_URL = "https://aviationweather.gov/api/data/metar"
SHORT = {"Arpt": "Airport", "Cnty": "County", "Exec": "Executive", "Fld": "Field", "Intl": "International",
         "Mem": "Memorial", "Muni": "Municipal", "Rgnl": "Regional"}  # fmt: skip
PAST_HOURS, AHEAD_HOURS = 24, 48
MPH_PER_KNOT = 1.15078
MPH_PER_MS = 2.23694
# HRRR winds follow its Lambert grid, which is turned from true north away from 97.5 W.
HRRR_CENTER, HRRR_TURN = -97.5, math.sin(math.radians(38.5))
# Ground this many meters off changes the temperature by about 1 F, and more near mountains.
MAX_HEIGHT_GAP = 100

_HOURLY_PRECIP = re.compile(r" P(\d{4})\b")
_GAUGE_OUT = re.compile(r" PNO\b")


def _get(url: str, **params) -> list[dict]:
    response = web.get(url, params={"format": "json", **params}, timeout=60)
    response.raise_for_status()
    return response.json() if response.content else []


def _row(when, temp_c, wind_mph, gust_mph, direction, precip) -> dict:
    """Return one time in Fahrenheit, miles per hour, degrees and inches."""
    return {
        "time": int(when.timestamp()),
        "temp": None if temp_c is None else round(temp_c * 1.8 + 32, 1),
        "wind": None if wind_mph is None else round(wind_mph, 1),
        "gust": None if gust_mph is None else round(gust_mph, 1),
        "dir": direction,
        "precip": None if precip is None else round(precip, 3),
    }


def observations(station: str, hours: int = PAST_HOURS) -> list[dict]:
    """Return the reports of the last hours, oldest first.

    Precipitation is only given in the last report of each hour, for that hour.
    """
    rows = []
    for entry in _get(METAR_URL, ids=station, hours=hours):
        when = datetime.fromtimestamp(entry["obsTime"], timezone.utc)
        precip = None
        remarks = entry["rawOb"].partition(" RMK")[2]
        # PNO means that the gauge is not working.
        if when.minute >= 50 and " AO2" in remarks and not _GAUGE_OUT.search(remarks):
            amount = _HOURLY_PRECIP.search(remarks)
            precip = int(amount[1]) / 100 if amount else 0
        wind, gust = entry.get("wspd"), entry.get("wgst")
        direction = entry.get("wdir")
        rows.append(
            _row(
                when,
                entry.get("temp"),
                None if wind is None else wind * MPH_PER_KNOT,
                None if gust is None else gust * MPH_PER_KNOT,
                direction if isinstance(direction, int) and wind else None,
                precip,
            )
        )
    return sorted(rows, key=lambda row: row["time"])


def names(stations: Sequence[str]) -> dict[str, str]:
    """Return the full names of stations, with their states, for those that have one."""
    found = {}
    for start in range(0, len(stations), 200):  # the service returns at most 400
        for info in _get(INFO_URL, ids=",".join(stations[start : start + 200])):
            if info["site"] == "UNK":
                continue
            words = [SHORT.get(word, word) for word in info["site"].split()]
            found[info["icaoId"]] = ", ".join(filter(None, [" ".join(words), info.get("state")]))
    return found


def points_around(path: Path, lat: float, lon: float, height: float | None) -> list[tuple]:
    """Return the 4 grid points around a place, each with its grid's identity.

    The first is the one that stands for the place best. That is the nearest one, unless its
    ground is much higher or lower than the place's. Then it is the one that is closest in
    height. The others follow by distance.
    """
    with open(path, "rb") as file:
        message = eccodes.codes_grib_new_from_file(file)
        around = eccodes.codes_grib_find_nearest(message, lat, lon, npoints=4)
        grid = eccodes.codes_get(message, "md5GridSection")
        eccodes.codes_release(message)
    around = sorted(around, key=lambda point: point.distance)
    if height is not None and abs(around[0].value - height) > MAX_HEIGHT_GAP:
        best = min(around, key=lambda point: abs(point.value - height))
        around.sort(key=lambda point: point is not best)
    return [(grid, point) for point in around]


def grid_point(path: Path, lat: float, lon: float, height: float | None) -> tuple[str, int]:
    """Return a grid's identity and the number of its point that stands for a place best."""
    grid, point = points_around(path, lat, lon, height)[0]
    return grid, point.index


def values_at(paths: list[Path], places: dict[str, int]) -> dict[str, float]:
    """Return each field in some GRIB files at the point that *places* gives for its grid."""
    values = {}
    for path in paths:
        with open(path, "rb") as file:
            while (message := eccodes.codes_grib_new_from_file(file)) is not None:
                point = places[eccodes.codes_get(message, "md5GridSection")]
                name = eccodes.codes_get(message, "shortName")
                values[name] = eccodes.codes_get_double_element(message, "values", point)
                eccodes.codes_release(message)
    return values


def wind_from(model: str, u: float, v: float, lon: float) -> float:
    """Return the direction that a model's wind blows from, in degrees from true north."""
    toward = math.degrees(math.atan2(u, v))
    if model == "hrrr":
        toward += HRRR_TURN * ((lon - HRRR_CENTER + 180) % 360 - 180)
    return (toward + 180) % 360


def _run_total(values: dict[str, float], fxx: int, blocks: dict[int, float]) -> float:
    """Return the precipitation since the start of a run, in mm.

    GFS gives average rates over blocks of up to 6 hours. *blocks* keeps the total at the end
    of each full one.
    """
    if "tp" in values:
        return values["tp"]
    first, last = models.rate_blocks(fxx)[-1]
    total = blocks.get(first, 0) + values["prate"] * (last - first) * 3600
    blocks[last] = total
    return total


def forecast(
    model: str,
    run: datetime,
    first: int,
    last: int,
    lat: float,
    lon: float,
    height: float | None,
    data: Path,
) -> list[dict]:
    """Return a run's forecasts from *first* to *last* hours at the point that fits a place."""
    lengths = [
        fxx
        # Totals count from the start of the run, so each hour needs the one before it.
        for fxx in range(max(1, first - 1), last + 1)
        if models.MODELS[model].has(run + timedelta(hours=fxx), fxx)
    ]
    with ThreadPoolExecutor(8) as pool:
        paths = list(
            pool.map(
                lambda fxx: models.download_point(model, run + timedelta(hours=fxx), fxx, data),
                lengths,
            )
        )
    terrain = models.download_terrain(model, run, data)
    places = dict(grid_point(path, lat, lon, height) for path in terrain)
    rows, before, blocks = [], 0, {}
    for fxx, files in zip(lengths, paths):
        values = values_at(files, places)
        u, v = values["10u"], values["10v"]
        wind = math.hypot(u, v)
        total = _run_total(values, fxx, blocks) / models.MM_PER_INCH
        rows.append(
            _row(
                run + timedelta(hours=fxx),
                values["2t"] - 273.15,
                wind * MPH_PER_MS,
                # The gust can be from another grid, or be too low in light wind.
                max(values["gust"], wind) * MPH_PER_MS,
                round(wind_from(model, u, v, lon)) % 360,
                max(0, total - before),
            )
        )
        before = total
    return [row for fxx, row in zip(lengths, rows) if fxx >= first]


def latest_runs(now: datetime) -> dict[str, list[datetime]]:
    """Return the runs to chart for each model, newest first.

    HRRR starts every hour, but only its 6-hourly runs reach two days ahead. A model without a
    complete run has none, so that the other one and the reports are still charted.
    """

    def find(model: str, hours: int, every: int = 6) -> set[datetime]:
        try:
            return {models.latest_run(model, hours, now, every=every)}
        except ValueError as error:
            print(f"Skipped: {error}", file=sys.stderr)
            return set()

    hrrr, gfs = models.MODELS["hrrr"], models.MODELS["gfs"]
    runs = find("hrrr", hrrr.max_fxx, every=1) | find("hrrr", hrrr.long_max_fxx)
    return {"hrrr": sorted(runs, reverse=True), "gfs": sorted(find("gfs", gfs.hourly_to))}


def place(station: str) -> tuple[float, float, float | None, str]:
    """Return a station's latitude, longitude, height in meters and name."""
    found = _get(INFO_URL, ids=station)
    if not found:
        raise ValueError(f"The Aviation Weather Center does not know the station {station}")
    return found[0]["lat"], found[0]["lon"], found[0].get("elev"), found[0]["site"]


def save_series(
    station: str, runs: dict[str, list[datetime]], now: datetime, data: Path, output: Path
) -> Path:
    """Save the last day of observations and two days of forecasts for the viewer to chart.

    Where a model's first run ends, its next run carries on.
    """
    lat, lon, height, name = place(station)
    series = {"observed": observations(station)}
    for model, starts in runs.items():
        rows = series[model] = []
        for run in starts:
            first = (rows[-1]["time"] - int(run.timestamp())) // 3600 + 1 if rows else 1
            last = math.ceil((now - run) / timedelta(hours=1)) + AHEAD_HOURS
            if run != starts[-1]:
                # The rest of a run that another completes may not be there yet.
                last = min(last, models.MODELS[model].max_fxx)
            rows += forecast(model, run, first, last, lat, lon, height, data)
    content = {
        "station": station,
        "name": name,
        "place": [lat, lon, height],
        "now": int(now.timestamp()),
        "runs": {model: [int(run.timestamp()) for run in starts] for model, starts in runs.items()},
        "series": series,
    }
    return save(output / f"series_{station}.json", json.dumps(content).encode())
