"""HRRR precipitation type flags and accumulated precipitation, from AWS."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import requests

from wx_models.categories import FREEZING_RAIN, ICE_PELLETS, RAIN, SNOW
from wx_models.files import existing, save

BASE_URL = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
MM_PER_INCH = 25.4

# Category -> (GRIB index name, cfgrib variable name)
PTYPE_FIELDS = {
    RAIN: ("CRAIN", "crain"),
    SNOW: ("CSNOW", "csnow"),
    FREEZING_RAIN: ("CFRZR", "cfrzr"),
    ICE_PELLETS: ("CICEP", "cicep"),
}


@dataclass(frozen=True)
class PtypeGrid:
    lats: np.ndarray
    lons: np.ndarray
    flags: dict[str, np.ndarray]


def file_url(run: datetime, fxx: int) -> str:
    return f"{BASE_URL}/hrrr.{run:%Y%m%d}/conus/hrrr.t{run:%H}z.wrfsfcf{fxx:02d}.grib2"


def byte_range(index: str, pattern: str) -> str:
    """Return the HTTP range of the one index line matching *pattern*."""
    lines = index.strip().splitlines()
    matches = [i for i, line in enumerate(lines) if re.search(pattern, line)]
    if len(matches) != 1:
        raise ValueError(f"Expected one GRIB field matching {pattern!r}, found {len(matches)}")
    start = int(lines[matches[0]].split(":")[1])
    # Fields packed in one message share an offset, so look for the next larger one.
    later = (int(line.split(":")[1]) for line in lines[matches[0] + 1 :])
    end = next((offset - 1 for offset in later if offset > start), "")
    return f"bytes={start}-{end}"


def _download_fields(run: datetime, fxx: int, patterns: list[str], path: Path) -> Path:
    """Save only the matching fields, not the whole file. Reuse the file if present."""
    if path.exists():
        return path
    if fxx > 18 and run.hour % 6:
        raise ValueError(
            f"HRRR F{fxx:02d} needs a run from 00, 06, 12 or 18 UTC, not {run:%H} UTC. "
            "Choose a valid time at one of those hours."
        )
    url = file_url(run, fxx)
    index = requests.get(url + ".idx", timeout=30)
    index.raise_for_status()
    messages = []
    for value in [byte_range(index.text, pattern) for pattern in patterns]:
        response = requests.get(url, headers={"Range": value}, timeout=60)
        response.raise_for_status()
        if response.status_code != 206:
            raise RuntimeError(f"Server ignored the byte range for {url}")
        messages.append(response.content)
    return save(path, b"".join(messages))


def _path(data: Path, valid: datetime, fxx: int, product: str) -> Path:
    run = valid - timedelta(hours=fxx)
    return data / f"hrrr_{product}_{run:%Y%m%d_%H}z_f{fxx:02d}.grib2"


def download_ptype(valid: datetime, fxx: int, data: Path) -> Path:
    patterns = [f":{name}:surface:" for name, _ in PTYPE_FIELDS.values()]
    path = _path(data, valid, fxx, "ptype")
    return _download_fields(valid - timedelta(hours=fxx), fxx, patterns, path)


def download_accum(valid: datetime, fxx: int, data: Path) -> Path:
    """Download the run-total precipitation, which covers *fxx* hours."""
    period = f"0-{fxx // 24} day" if fxx % 24 == 0 else f"0-{fxx} hour"
    path = _path(data, valid, fxx, "accum")
    pattern = f":APCP:surface:{period} acc fcst:"
    return _download_fields(valid - timedelta(hours=fxx), fxx, [pattern], path)


def _read(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    import cfgrib

    fields = {}
    lats = lons = None
    for dataset in cfgrib.open_datasets(str(existing(path)), backend_kwargs={"indexpath": ""}):
        lats, lons = dataset["latitude"].values, dataset["longitude"].values
        fields.update({str(name): dataset[name].values for name in dataset.data_vars})
    return lats, np.where(lons > 180, lons - 360, lons), fields


def read_ptype(valid: datetime, fxx: int, data: Path) -> PtypeGrid:
    lats, lons, fields = _read(_path(data, valid, fxx, "ptype"))
    flags = {category: fields[short] == 1 for category, (_, short) in PTYPE_FIELDS.items()}
    return PtypeGrid(lats, lons, flags)


def read_accum(
    valid: datetime, fxx: int, data: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return latitudes, longitudes and precipitation in inches."""
    lats, lons, fields = _read(_path(data, valid, fxx, "accum"))
    return lats, lons, fields["tp"] / MM_PER_INCH
