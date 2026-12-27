"""Compare HRRR's precipitation of each type with stations, and with the observed estimate."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from wx_models import amounts, models, reports
from wx_models.categories import CATEGORIES
from wx_models.files import save

FILE = "comparison.json"
MM_PER_INCH = 25.4
AREA_KM = 100  # the area compared is this close to a station in the lower 48 states
BOX = 0.25  # degrees, to compare where the precipitation fell
WEST, EAST, SOUTH, NORTH = -126, -66, 24, 50
LEAST_HOURS = 20  # with a type at stations, or its amount is not compared
LEAST_INCHES = 0.01


def broken_gauges(hourly: pd.DataFrame) -> set[str]:
    """Return the stations whose gauge had an inch more than MRMS, and three times as much."""
    totals = hourly.dropna(subset=["mrms"]).groupby("station")[["amount", "mrms"]].sum()
    excess = totals["amount"] - totals["mrms"]
    return set(totals.index[(excess > MM_PER_INCH) & (totals["amount"] > 3 * totals["mrms"])])


def usable(hourly: pd.DataFrame) -> pd.DataFrame:
    """Return the hours with an observer and a working gauge, with the mm of each type.

    Hours with precipitation but no amount are left out. Without either, it was dry. The type
    columns are from the gauge, and those starting with ``mrms`` from MRMS at the station.
    """
    hourly = hourly[~hourly["station"].isin(broken_gauges(hourly))]
    names = [*CATEGORIES, "Unknown"]
    minutes = hourly[names].sum(axis=1)
    measures = hourly.groupby("station")["amount"].transform(lambda amount: amount.notna().any())
    keep = hourly["staffed"] & (hourly["amount"].notna() | ((minutes == 0) & measures))
    found, minutes = hourly[keep].copy(), minutes[keep]
    amount = found["amount"].fillna(0)
    for name in names:
        share = found[name] / minutes.where(minutes > 0)
        found[f"mrms {name}"] = (found["mrms"] * share).fillna(0)
        found[name] = (amount * found[name] / minutes.where(minutes > 0)).fillna(0)
    # An amount in an hour without any reported precipitation has no type either.
    found["Unknown"] += amount.where(minutes == 0, 0)
    return found


def at_stations(run: datetime, last: int, hourly: pd.DataFrame, data: Path) -> pd.DataFrame:
    """Return usable station hours with what a HRRR run had at the closest grid point."""
    lats, lons, _ = models.read_ptype("hrrr", *_any_map(data), data)
    _, nearest = cKDTree(reports.points(lats, lons)).query(
        reports.points(hourly["lat"], hourly["lon"])
    )
    hourly, rows = hourly.assign(nearest=nearest), []
    for fxx, *ways in amounts.hours(run, last, data):
        now = hourly[hourly["end"] == pd.Timestamp(run + timedelta(hours=fxx))]
        columns = {
            f"{way} {name}": parts[name].ravel()[now["nearest"]]
            for way, parts in zip(amounts.WAYS, ways, strict=True)
            for name in parts
        }
        rows.append(now.assign(fxx=fxx, **columns))
    return pd.concat(rows, ignore_index=True)


def _any_map(data: Path) -> tuple[datetime, int]:
    """Return the valid time and length of a downloaded HRRR forecast, as all share a grid."""
    path = next(iter(sorted(data.glob("hrrr_ptype_*.grib2"))))
    run, fxx = path.stem.removeprefix("hrrr_ptype_").split("z_f")
    start = datetime.strptime(f"{run}+0000", "%Y%m%d_%H%z")
    return start + timedelta(hours=int(fxx)), int(fxx)


def score_stations(rows: pd.DataFrame, fxx: int) -> dict:
    """Add up the inches at all stations over the first *fxx* hours of a run, by type."""
    rows = rows[rows["fxx"] <= fxx]
    result = {"stations": int(rows["station"].nunique()), "hours": len(rows)}
    for name in (*CATEGORIES, "Unknown"):
        result[name] = {"hours": int((rows[name] > 0).sum()), "observed": _inches(rows[name].sum())}
        for way in amounts.WAYS if name in CATEGORIES else ():
            result[name][way] = _inches(rows[f"{way} {name}"].sum())
        result[name]["mrms"] = _inches(rows[f"mrms {name}"].sum())
    return result


def _inches(mm: float) -> float:
    return round(float(mm) / MM_PER_INCH, 3)


def _boxes(lats, lons, values, inside) -> np.ndarray:
    """Return the mean of each box, and nothing where the box has no points inside the area."""
    shape = round((NORTH - SOUTH) / BOX), round((EAST - WEST) / BOX)
    rows = np.floor((lats[inside] - SOUTH) / BOX).astype(int)
    columns = np.floor((lons[inside] - WEST) / BOX).astype(int)
    keep = (rows >= 0) & (rows < shape[0]) & (columns >= 0) & (columns < shape[1])
    flat = rows[keep] * shape[1] + columns[keep]
    size = shape[0] * shape[1]
    count = np.bincount(flat, minlength=size)
    total = np.bincount(flat, np.nan_to_num(values[inside][keep]), minlength=size)
    return np.where(count, total / np.maximum(count, 1), np.nan).reshape(shape)


def overlap(observed: Mapping, forecast: Mapping) -> dict:
    """Compare two maps of boxes for each type.

    The result is the share of both that is in the same places, from 0 to 1. It is missing
    where there was next to nothing.
    """
    lats = SOUTH + BOX * (np.arange(round((NORTH - SOUTH) / BOX)) + 0.5)
    weight, result = np.cos(np.radians(lats))[:, None], {}
    for name in CATEGORIES:
        obs, fcst = observed[name], forecast[name]
        both = np.isfinite(obs) & np.isfinite(fcst)
        obs, fcst = (np.where(both, field, 0) * weight for field in (obs, fcst))
        if obs.max() < LEAST_INCHES * MM_PER_INCH:
            result[name] = None
            continue
        result[name] = round(float(2 * np.minimum(obs, fcst).sum() / (obs + fcst).sum()), 3)
    return result


def _near(lats, lons, stations: pd.DataFrame) -> np.ndarray:
    tree = cKDTree(reports.points(stations["lat"], stations["lon"]))
    distance, _ = tree.query(reports.points(lats, lons), distance_upper_bound=AREA_KM)
    return np.isfinite(distance).reshape(lats.shape)


def compare_run(run: datetime, lengths: list[int], hourly: pd.DataFrame, data: Path) -> dict:
    """Return the comparisons of one run, by valid time and forecast length."""
    rows = at_stations(run, max(lengths), usable(hourly), data)
    places = hourly.drop_duplicates("station")
    lats, lons, _ = models.read_ptype("hrrr", *_any_map(data), data)
    inside, near, result = _near(lats, lons, places), None, {}
    for fxx in lengths:
        valid = run + timedelta(hours=fxx)
        obs_lats, obs_lons, parts = reports.read_estimate(valid, fxx, data)
        if near is None:
            obs_lons, obs_lats = np.meshgrid(obs_lons, obs_lats)
            near = obs_lats, obs_lons, _near(obs_lats, obs_lons, places)
        observed = {name: _boxes(*near[:2], parts[name], near[2]) for name in CATEGORIES}
        found = {"stations": score_stations(rows, fxx), "overlap": {}}
        for way in amounts.WAYS:
            fields = amounts.read(way, valid, fxx, data)
            boxes = {name: _boxes(lats, lons, fields[name], inside) for name in CATEGORIES}
            found["overlap"][way] = overlap(observed, boxes)
        result.setdefault(f"{valid:%Y%m%d_%H}", {})[str(fxx)] = found
    return result


def save_all(found: list[dict], output: Path) -> Path:
    """Put the comparisons of all runs in one file, for the viewer."""
    merged = {}
    for one in found:
        for valid, lengths in one.items():
            merged.setdefault(valid, {}).update(lengths)
    content = {"least": LEAST_HOURS, "windows": merged}
    return save(output / FILE, json.dumps(content).encode())
