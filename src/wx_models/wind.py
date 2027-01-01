"""Compare the winds that the models forecast at an airport with its reports, over many days."""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import eccodes
import numpy as np

from wx_models import models, station
from wx_models.clock import MOUNTAIN
from wx_models.files import save

# Forecasts of these lengths cover every hour once, from the runs at 00, 06, 12 and 18 UTC.
FIRST, LAST = 7, 12
FILL_HOURS = 96  # a request for more reports than this could be cut off
KEEP_DAYS = 366
PERIODS = (30, 365)  # days
MIN_HOURS = 48
CALM = 3  # Airports report less than 3 knots as calm.
STEERING = 5  # Direction is only compared from this many knots, as light winds wander.
MAX_TURN = 45  # degrees off that still count as the right direction
MAX_WAIT = 20 * 60  # seconds between a report and the whole hour
# Reports give tens of degrees, so each of 12 directions stands for 3 of them.
DIRECTIONS = 12


def rows_path(output: Path, airport: str) -> Path:
    return output / f"wind_{airport}.jsonl"


def summary_path(output: Path, airport: str) -> Path:
    return output / f"wind_{airport}.json"


def _read(path: Path) -> dict[int, dict]:
    lines = path.read_text().splitlines() if path.exists() else []
    return {row["time"]: row for row in map(json.loads, lines)}


def reported(rows: list[dict], hour: int) -> list | None:
    """Return the speed in knots and direction that an airport reported closest to an hour."""
    near = [row for row in rows if row["wind"] is not None and abs(row["time"] - hour) <= MAX_WAIT]
    if not near:
        return None
    best = min(near, key=lambda row: abs(row["time"] - hour))
    return [round(best["wind"] / station.MPH_PER_KNOT), best["dir"]]


def _length(valid: datetime) -> int:
    return FIRST + (valid.hour - FIRST) % models.LONG_RUN_INTERVAL


def _forecast(model: str, valid: datetime, points: list, data: Path) -> list[list[int]]:
    """Return the speed in knots and the direction at each point, as an airport would give them."""
    path = models.download_wind(model, valid, _length(valid), data)
    values = {}
    with open(path, "rb") as file:
        while (message := eccodes.codes_grib_new_from_file(file)) is not None:
            if eccodes.codes_get(message, "md5GridSection") != points[0][0]:
                raise ValueError(f"{path.name} has another grid than the model's terrain")
            values[eccodes.codes_get(message, "shortName")] = eccodes.codes_get_double_elements(
                message, "values", [point.index for _, point in points]
            )
            eccodes.codes_release(message)
    found = []
    for (_, point), u, v in zip(points, values["10u"], values["10v"]):
        knots = math.hypot(u, v) * station.MPH_PER_MS / station.MPH_PER_KNOT
        direction = station.wind_from(model, u, v, point.lon)
        found.append([round(knots), round(direction / 10) % 36 * 10])
    return found


def _describe(points: list, lat: float, lon: float) -> list[dict]:
    """Say where grid points are from a place: how far, in which direction and how high."""
    found = []
    for _, point in points:
        east = (point.lon - lon + 180) % 360 - 180
        bearing = math.degrees(math.atan2(east * math.cos(math.radians(lat)), point.lat - lat))
        found.append(
            {
                "km": round(point.distance, 1),
                "toward": round(bearing) % 360,
                "height": round(point.value),
            }
        )
    return found


def update(airport: str, now: datetime, data: Path, output: Path) -> Path:
    """Add the hours since the last time, up to 4 days, and save a summary for the viewer.

    The first point of each model is the one that the airport's chart uses. The others are the
    rest of the 4 around the airport.
    """
    lat, lon, height, _ = station.place(airport)
    last = now.replace(minute=0, second=0, microsecond=0)
    points = {}
    for model in models.MODELS:
        # The winds are in the first of a model's files for one place.
        terrain = models.download_terrain(model, last - timedelta(hours=_length(last)), data)[0]
        points[model] = station.points_around(terrain, lat, lon, height)

    path = rows_path(output, airport)
    rows, reports = _read(path), station.observations(airport, FILL_HOURS)
    hours = [last - timedelta(hours=hour) for hour in range(FILL_HOURS)]
    missing = {
        valid: found
        for valid in hours
        if int(valid.timestamp()) not in rows
        and (found := reported(reports, int(valid.timestamp())))
    }

    def make(valid: datetime) -> dict:
        found = {model: _forecast(model, valid, points[model], data) for model in points}
        return {"time": int(valid.timestamp()), "observed": missing[valid], **found}

    with ThreadPoolExecutor(8) as pool:
        rows |= {row["time"]: row for row in pool.map(make, missing)}
    oldest = (now - timedelta(days=KEEP_DAYS)).timestamp()
    kept = [row for when, row in sorted(rows.items()) if when >= oldest]
    save(path, "".join(f"{json.dumps(row)}\n" for row in kept).encode())
    content = {
        "lengths": [FIRST, LAST],
        "points": {model: _describe(around, lat, lon) for model, around in points.items()},
        "periods": {
            days: summarize([r for r in kept if r["time"] >= now.timestamp() - days * 86400])
            for days in PERIODS
        },
    }
    return save(summary_path(output, airport), json.dumps(content).encode())


def _mean_wind(speed: np.ndarray, direction: np.ndarray) -> list:
    """Return the average speed in mph, the average direction and how steady it is, 0 to 1.

    The direction is that of the average of the winds as arrows. Where they point all ways,
    they cancel out and the direction means little. Variable winds have no direction.
    """
    known = np.isfinite(direction) | (speed == 0)
    angle = np.radians(np.where(speed[known] == 0, 0, direction[known]))
    east = (speed[known] * np.sin(angle)).mean() if known.any() else 0
    north = (speed[known] * np.cos(angle)).mean() if known.any() else 0
    mean = speed.mean()
    steady = math.hypot(east, north) / mean if mean else 0
    from_ = round(math.degrees(math.atan2(east, north))) % 360
    return [round(mean * station.MPH_PER_KNOT, 1), from_, round(steady, 2)]


def _composite(speed: np.ndarray, direction: np.ndarray, hours: np.ndarray) -> dict:
    """Return the average for each hour of the day, and how often it blows from each direction."""
    blows = (speed > 0) & np.isfinite(direction)
    sector = np.round(direction[blows] / (360 / DIRECTIONS)).astype(int) % DIRECTIONS
    by_hour = [
        _mean_wind(speed[hours == hour], direction[hours == hour]) if (hours == hour).any() else None
        for hour in range(24)
    ]
    return {
        "mean": round(speed.mean() * station.MPH_PER_KNOT, 1),
        "calm": round((speed == 0).mean(), 3),
        "by_hour": by_hour,
        "from": (np.bincount(sector, minlength=DIRECTIONS) / len(speed)).round(3).tolist(),
    }


def summarize(rows: list[dict]) -> dict | None:
    """Put many hours together, or return None if there are too few to say much."""
    if len(rows) < MIN_HOURS:
        return None
    times = [datetime.fromtimestamp(row["time"], timezone.utc) for row in rows]
    hours = np.array([when.astimezone(MOUNTAIN).hour for when in times])
    speed, direction = np.array([row["observed"] for row in rows], dtype=float).T
    compared = (speed >= STEERING) & np.isfinite(direction)
    result = {
        "since": rows[0]["time"],
        "hours": len(rows),
        "compared": int(compared.sum()),
        "observed": _composite(speed, direction, hours),
    }
    for model in models.MODELS:
        winds = np.array([row[model] for row in rows], dtype=float)  # hour, point, speed or from
        winds[..., 0][winds[..., 0] < CALM] = 0
        turn = np.abs((winds[..., 1] - direction[:, None] + 180) % 360 - 180)[compared]
        result[model] = _composite(*winds[:, 0].T, hours) | {
            "points": [
                {
                    "mean": round(winds[:, n, 0].mean() * station.MPH_PER_KNOT, 1),
                    "miss": round(
                        np.abs(winds[:, n, 0] - speed).mean() * station.MPH_PER_KNOT, 1
                    ),
                    "right": round((turn[:, n] <= MAX_TURN).mean(), 2) if compared.any() else None,
                }
                for n in range(winds.shape[1])
            ]
        }
    return result
