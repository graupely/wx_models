"""Read selected fields from HRRR GRIB2 files on AWS, without whole-file downloads."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import requests

from wx_models.ptype.categories import FREEZING_RAIN, ICE_PELLETS, RAIN, SNOW

BASE_URL = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"

# Category -> (GRIB index name, cfgrib variable name)
PTYPE_FIELDS = {
    RAIN: ("CRAIN", "crain"),
    SNOW: ("CSNOW", "csnow"),
    FREEZING_RAIN: ("CFRZR", "cfrzr"),
    ICE_PELLETS: ("CICEP", "cicep"),
}


@dataclass(frozen=True)
class PtypeGrid:
    """HRRR categorical precipitation type flags on the model grid."""

    lats: np.ndarray
    lons: np.ndarray
    flags: dict[str, np.ndarray]


def file_url(run: datetime, fxx: int, product: str = "wrfsfc") -> str:
    return f"{BASE_URL}/hrrr.{run:%Y%m%d}/conus/hrrr.t{run:%H}z.{product}f{fxx:02d}.grib2"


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


def download_fields(
    run: datetime,
    fxx: int,
    patterns: Sequence[str],
    path: Path,
    product: str = "wrfsfc",
) -> Path:
    """Save the fields matching *patterns* as one GRIB2 file, reusing it if present."""
    if path.exists():
        return path
    url = file_url(run, fxx, product)
    response = requests.get(url + ".idx", timeout=30)
    response.raise_for_status()
    ranges = [byte_range(response.text, pattern) for pattern in patterns]

    messages = []
    for value in ranges:
        response = requests.get(url, headers={"Range": value}, timeout=60)
        response.raise_for_status()
        if response.status_code != 206:
            raise RuntimeError(f"Server ignored the byte range for {url}")
        messages.append(response.content)

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.part")
    partial.write_bytes(b"".join(messages))
    partial.replace(path)
    return path


def load_ptype(run: datetime, fxx: int, cache_dir: Path) -> PtypeGrid:
    """Fetch HRRR's own precipitation type flags for one forecast."""
    import cfgrib

    path = download_fields(
        run,
        fxx,
        [f":{name}:surface:" for name, _ in PTYPE_FIELDS.values()],
        Path(cache_dir) / f"hrrr_{run:%Y%m%d_%H}z_f{fxx:02d}_ptype.grib2",
    )
    fields = {}
    lats = lons = None
    for dataset in cfgrib.open_datasets(str(path), backend_kwargs={"indexpath": ""}):
        lats, lons = dataset["latitude"].values, dataset["longitude"].values
        fields.update({str(name): dataset[name].values for name in dataset.data_vars})

    missing = [short for _, short in PTYPE_FIELDS.values() if short not in fields]
    if missing:
        raise ValueError(f"{path} is missing {missing}; it has {sorted(fields)}")
    return PtypeGrid(
        lats=lats,
        lons=np.where(lons > 180, lons - 360, lons),
        flags={category: fields[short] == 1 for category, (_, short) in PTYPE_FIELDS.items()},
    )
