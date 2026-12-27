"""Hourly precipitation of each type at ASOS stations, from all of their METARs.

Automated stations cannot recognise ice pellets, and often report them as unknown
precipitation. Only stations where an observer adds to the reports are used, hour by hour.
"""

from __future__ import annotations

import csv
import io
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

from wx_models import asos, mrms, web
from wx_models.categories import CATEGORIES, FREEZING_RAIN, ICE_PELLETS
from wx_models.files import existing, save

HOUR = timedelta(hours=1)
MM_PER_HUNDREDTH = 0.254
# Routine reports are made 4 to 10 minutes before the hour. They hold the total since the last.
ROUTINE_MINUTES = range(50, 60)
LONGEST = timedelta(minutes=75)  # that a report is taken to hold for, if no other follows
ICE_KM = 200  # automated stations are not trusted this close to ice or unknown types
REACH_KM = 250  # how far a station can stand in for the type
NEIGHBOURS = 5
STEP = 4  # cells of the 4 km grid
_AMOUNT = re.compile(r" P(\d{4})\b")
_ICE = re.compile(r" I1(\d{3})\b")  # ice that built up on the freezing rain sensor


def _path(data: Path) -> Path:
    return data / "asos_all_reports.csv"


def download(start: datetime, end: datetime, data: Path) -> Path:
    """Save every METAR from *start* to *end*. This is quicker than one time after another."""
    path = _path(data)
    if path.exists():
        return path
    with web.session(tries=6) as session:
        response = session.get(f"{asos.ARCHIVE_URL}/doc/ghcnh-station-list.csv", timeout=60)
        response.raise_for_status()

        def fetch(station: dict[str, str]) -> list[tuple]:
            url = asos.file_url(station["GHCN_ID"], start.year)
            try:
                rows, _ = asos.rows_between(session, url, start - LONGEST, end)
            except requests.HTTPError as error:
                # 404: no reports that year. 416: too few to need a second part.
                if error.response.status_code in (404, 416):
                    return []
                raise
            return [
                report
                for row in rows
                for report in asos.parse_row(station, row)
            ]

        with ThreadPoolExecutor(web.WORKERS) as pool:
            reports = list(pool.map(fetch, asos.parse_stations(response.text)))
    text = io.StringIO()
    csv.writer(text).writerows([asos.HEADER, *(row for rows in reports for row in rows)])
    return save(path, text.getvalue().encode())


def _shares(times: np.ndarray, types: list, end: np.datetime64) -> tuple[np.ndarray, float]:
    """Return the minutes of each type in an hour, and those of an unknown type.

    A report holds until the next one. Types at the same time share it evenly.
    """
    minutes, unknown = np.zeros(len(CATEGORIES)), 0.0
    start = end - np.timedelta64(60, "m")
    for place, when in enumerate(times):
        until = when + np.timedelta64(LONGEST)
        if place + 1 < len(times):
            until = min(until, times[place + 1])
        lasts = (min(until, end) - max(when, start)) / np.timedelta64(1, "m")
        if lasts <= 0 or not types[place]:
            continue
        known = [CATEGORIES.index(name) for name in types[place] if name in CATEGORIES]
        if known:
            minutes[known] += lasts / len(known)
        else:
            unknown += lasts
    return minutes, unknown


def hourly(data: Path) -> pd.DataFrame:
    """Return a row for each station and hour that has a routine report.

    ``amount`` and ``ice`` are in mm, and missing where they were not reported. The columns
    named by type are minutes. ``staffed`` is whether an observer added to the hour's reports.
    """
    reports = pd.read_csv(existing(_path(data)), dtype={"station": str, "metar": str})
    reports["valid"] = pd.to_datetime(reports["valid"], utc=True)
    reports = reports.drop_duplicates(["station", "valid", "metar"]).sort_values(
        ["station", "valid"], kind="stable"
    )
    reports["types"] = [asos.types_in_metar(metar) for metar in reports["metar"]]
    reports["auto"] = reports["metar"].str.contains(" AUTO ")
    rows = []
    for station, group in reports.groupby("station", sort=False):
        able = group[group["types"].notna()]
        times = able["valid"].dt.tz_localize(None).to_numpy("datetime64[ns]")
        types, auto = able["types"].tolist(), able["auto"].to_numpy()
        for report in able[able["valid"].dt.minute.isin(ROUTINE_MINUTES)].itertuples():
            end = report.valid.ceil("h")
            stamp = np.datetime64(end.tz_localize(None))
            first = max(np.searchsorted(times, stamp - np.timedelta64(135, "m")), 0)
            last = np.searchsorted(times, stamp)
            minutes, unknown = _shares(times[first:last], types[first:last], stamp)
            since = np.searchsorted(times, stamp - np.timedelta64(60, "m"))
            amount, ice = _AMOUNT.search(report.metar), _ICE.search(report.metar)
            rows.append(
                (station, end, report.lat, report.lon, not auto[since:last].any(),
                 int(amount[1]) * MM_PER_HUNDREDTH if amount else np.nan,
                 int(ice[1]) * MM_PER_HUNDREDTH if ice else np.nan, *minutes, unknown)
            )  # fmt: skip
    columns = ["station", "end", "lat", "lon", "staffed", "amount", "ice", *CATEGORIES, "Unknown"]
    return pd.DataFrame(rows, columns=columns).drop_duplicates(["station", "end"], keep="last")


def points(lats, lons) -> np.ndarray:
    """Return places as points in km, so that distances between them can be looked up."""
    lat, lon = np.radians(np.ravel(lats)), np.radians(np.ravel(lons))
    across = np.cos(lat)
    return 6371 * np.column_stack([across * np.cos(lon), across * np.sin(lon), np.sin(lat)])


def reliable(hour: pd.DataFrame) -> pd.DataFrame:
    """Return the stations whose types can be trusted in one hour, with precipitation of a type.

    An automated station counts if no station within ICE_KM reported ice or an unknown type.
    """
    icy = hour[(hour[[FREEZING_RAIN, ICE_PELLETS, "Unknown"]] > 0).any(axis=1)]
    known = hour[hour[list(CATEGORIES)].sum(axis=1) > 0]
    if icy.empty or known.empty:
        return known
    tree = cKDTree(points(icy["lat"], icy["lon"]))
    distance, _ = tree.query(points(known["lat"], known["lon"]))
    return known[known["staffed"] | (distance > ICE_KM)]


def shares(hour: pd.DataFrame, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Estimate the share of each type at some places in one hour, from the closest stations.

    The result has a row for each category. It is missing where no station is close enough.
    """
    stations = reliable(hour)
    result = np.full((len(CATEGORIES), np.size(lats)), np.nan)
    if stations.empty:
        return result
    minutes = stations[list(CATEGORIES)].to_numpy()
    minutes = np.vstack([minutes / minutes.sum(axis=1, keepdims=True), np.zeros(len(CATEGORIES))])
    tree = cKDTree(points(stations["lat"], stations["lon"]))
    distance, index = tree.query(
        points(lats, lons), k=NEIGHBOURS, distance_upper_bound=REACH_KM
    )
    # Places without enough stations point to the row of zeros, at an infinite distance.
    weight = 1 / np.maximum(distance, 5) ** 2
    near = weight.sum(axis=1)
    total = np.einsum("ij,ijk->ik", weight, minutes[index])
    result[:, near > 0] = (total[near > 0] / near[near > 0, None]).T
    return result


def _estimate_path(data: Path, end: datetime) -> Path:
    return data / f"observed_{end:%Y%m%d_%H}z.npz"


def estimate_hour(end: datetime, hour: pd.DataFrame, data: Path) -> Path:
    """Split one hour of MRMS precipitation by the types that stations reported around it.

    Precipitation too far from any such station is kept as of an unknown type.
    """
    path = _estimate_path(data, end)
    if path.exists():
        return path
    lats, lons, inches = mrms.read_accum(end, 1, data)
    # Shares change slowly, so they are worked out on every STEP-th row and column.
    coarse_lats, coarse_lons = np.meshgrid(lats[::STEP], lons[::STEP], indexing="ij")
    found = shares(hour, coarse_lats, coarse_lons).reshape(-1, *coarse_lats.shape)
    found = found.repeat(STEP, axis=1).repeat(STEP, axis=2)[:, : len(lats), : len(lons)]
    known = np.isfinite(found[0])
    parts = np.where(known, found * inches, 0) * mrms.MM_PER_INCH
    content = dict(zip(CATEGORIES, parts.astype(np.float32), strict=True))
    content["Unknown"] = (np.where(known, 0, inches) * mrms.MM_PER_INCH).astype(np.float32)
    partial = path.with_suffix(".part.npz")
    np.savez_compressed(partial, lats=lats, lons=lons, **content)
    return partial.replace(path)


def mrms_at(hourly: pd.DataFrame, data: Path) -> np.ndarray:
    """Return the MRMS precipitation in mm at each station and hour, whatever its type."""
    result = pd.Series(np.nan, hourly.index)
    for end, hour in hourly.groupby("end"):
        path = _estimate_path(data, end)
        if not path.exists():
            continue
        with np.load(path) as file:
            total = sum(file[name] for name in (*CATEGORIES, "Unknown"))
            row = np.abs(file["lats"][:, None] - hour["lat"].to_numpy()).argmin(axis=0)
            column = np.abs(file["lons"][:, None] - hour["lon"].to_numpy()).argmin(axis=0)
        result[hour.index] = total[row, column]
    return result.to_numpy()


def read_estimate(
    valid: datetime, hours: int, data: Path
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Return latitudes, longitudes and the observed mm by type over the *hours* before a time."""
    totals = {}
    for back in range(hours):
        with np.load(existing(_estimate_path(data, valid - back * HOUR))) as file:
            lats, lons = file["lats"], file["lons"]
            for name in (*CATEGORIES, "Unknown"):
                totals[name] = totals.get(name, 0) + file[name]
    return lats, lons, totals
