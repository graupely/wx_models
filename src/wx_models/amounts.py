"""Hourly precipitation of each type in HRRR forecasts, as liquid.

HRRR saves its total precipitation, and how much of it was snow (with cloud ice), graupel and
freezing rain. These add up: what is left of the total is rain. It has no ice pellets of its
own. They are graupel in its microphysics, as that is what raindrops freeze into.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from wx_models import models
from wx_models.categories import CATEGORIES, FREEZING_RAIN, ICE_PELLETS, RAIN, SNOW
from wx_models.files import existing

GRAUPEL = "Graupel"  # that is not ice pellets
FREEZING = 273.15
WAYS = ("microphysics", "flags")  # to tell the types apart
FLAGS = ("CRAIN", "CSNOW", "CFRZR", "CICEP")  # in the order of CATEGORIES


def _fields(fxx: int) -> list[str]:
    hour = f"{fxx - 1}-{fxx} hour acc fcst"
    now = f"{fxx} hour fcst"
    return [
        *(f"{name}:surface:{hour}" for name in ("APCP", "WEASD", "FROZR")),
        models.total_field("FRZR", fxx),  # it is only saved as a total since the start
        *(f"{name}:surface:{now}" for name in FLAGS),
        f"HGT:highest tropospheric freezing level:{now}",
        f"HGT:surface:{now}",
        f"TMP:2 m above ground:{now}",
    ]


def _path(data: Path, run: datetime, fxx: int) -> Path:
    return data / f"hrrr_hour_{run:%Y%m%d_%H}z_f{fxx:03d}.grib2"


def download_hour(run: datetime, fxx: int, data: Path) -> Path:
    """Download what one hour of a HRRR forecast needs, which is about 6 MB."""
    url = models.MODELS["hrrr"].url.format(run=run, fxx=fxx)
    return models.download_fields(url, _fields(fxx), _path(data, run, fxx))


def _read(run: datetime, fxx: int, data: Path) -> dict[str, np.ndarray]:
    names = ("total", "snow", "graupel", "freezing rain", *FLAGS, "melting", "ground", "t2m")
    return dict(zip(names, models.read_messages(_path(data, run, fxx)), strict=True))


def from_microphysics(now: dict[str, np.ndarray], freezing_rain: np.ndarray) -> dict:
    """Split one hour's precipitation by what the microphysics made of it.

    Graupel counts as ice pellets where the ground is freezing and air above it is not.
    """
    iced = (now["t2m"] < FREEZING) & (now["melting"] > now["ground"])
    frozen = now["snow"] + now["graupel"]
    return {
        # The parts can add up to slightly more than the total, which is interpolated apart.
        RAIN: np.maximum(now["total"] - frozen - freezing_rain, 0),
        SNOW: now["snow"],
        FREEZING_RAIN: freezing_rain,
        ICE_PELLETS: np.where(iced, now["graupel"], 0),
        GRAUPEL: np.where(iced, 0, now["graupel"]),
    }


def from_flags(now: dict[str, np.ndarray], before: dict[str, np.ndarray] | None) -> dict:
    """Split one hour's precipitation evenly among the types flagged at its start and end.

    Without any flag it is rain or snow, depending on the temperature.
    """
    flags = np.array([now[name] == 1 for name in FLAGS], dtype=float)
    if before is not None:
        flags += [before[name] == 1 for name in FLAGS]
    none = flags.sum(axis=0) == 0
    flags[CATEGORIES.index(RAIN)][none & (now["t2m"] >= FREEZING)] = 1
    flags[CATEGORIES.index(SNOW)][none & (now["t2m"] < FREEZING)] = 1
    return dict(zip(CATEGORIES, now["total"] * flags / flags.sum(axis=0), strict=True))


def hours(run: datetime, last: int, data: Path):
    """Yield the length, and the precipitation in mm by type both ways, for each hour of a run."""
    before, fallen = None, 0
    for fxx in range(1, last + 1):
        now = _read(run, fxx, data)
        # Packing can make a total go down a little.
        freezing_rain = np.maximum(now["freezing rain"] - fallen, 0)
        yield fxx, from_microphysics(now, freezing_rain), from_flags(now, before)
        before, fallen = now, now["freezing rain"]


def _sum_path(data: Path, run: datetime, fxx: int) -> Path:
    return data / f"amounts_{run:%Y%m%d_%H}z_f{fxx:03d}.npz"


def add_up(run: datetime, lengths: list[int], data: Path) -> list[Path]:
    """Save the totals in mm from the start of a run to each length."""
    paths = [_sum_path(data, run, fxx) for fxx in lengths]
    if all(path.exists() for path in paths):
        return paths
    totals = {}
    for fxx, *ways in hours(run, max(lengths), data):
        for way, parts in zip(WAYS, ways, strict=True):
            for name, amount in parts.items():
                key = f"{way} {name}"
                totals[key] = totals.get(key, 0) + amount.astype(np.float32)
        if fxx in lengths:
            path = _sum_path(data, run, fxx)
            partial = path.with_suffix(".part.npz")
            np.savez(partial, **totals)
            partial.replace(path)
    return paths


def read(way: str, valid: datetime, fxx: int, data: Path) -> dict[str, np.ndarray]:
    """Return a forecast's precipitation in mm by type, by one of the WAYS to tell them apart."""
    path = existing(_sum_path(data, valid - timedelta(hours=fxx), fxx))
    with np.load(path) as file:
        return {
            key.removeprefix(f"{way} "): file[key] for key in file.files if key.startswith(way)
        }
