"""MRMS multi-sensor precipitation analysis (Pass 2), from the AWS archive."""

from __future__ import annotations

import gzip
from datetime import datetime
from pathlib import Path

import numpy as np
import requests

from wx_models.files import existing, save

BASE_URL = "https://noaa-mrms-pds.s3.amazonaws.com/CONUS"
ACCUM_HOURS = (1, 3, 6, 12, 24, 48)
MM_PER_INCH = 25.4
# Average 4 x 4 cells, taking the 0.01 degree grid to about 4 km, near HRRR's 3 km.
COARSEN = 4


def file_url(valid: datetime, hours: int) -> str:
    product = f"MultiSensor_QPE_{hours:02d}H_Pass2_00.00"
    return f"{BASE_URL}/{product}/{valid:%Y%m%d}/MRMS_{product}_{valid:%Y%m%d-%H}0000.grib2.gz"


def _path(data: Path, valid: datetime, hours: int) -> Path:
    return data / f"mrms_accum_{valid:%Y%m%d_%H}z_{hours:02d}h.grib2"


def download_accum(valid: datetime, hours: int, data: Path) -> Path:
    path = _path(data, valid, hours)
    if path.exists():
        return path
    response = requests.get(file_url(valid, hours), timeout=90)
    response.raise_for_status()
    return save(path, gzip.decompress(response.content))


def coarsen(field: np.ndarray, factor: int = COARSEN) -> np.ndarray:
    """Average blocks of cells. A block with any missing cell is missing."""
    ny, nx = (size // factor * factor for size in field.shape)
    blocks = field[:ny, :nx].reshape(ny // factor, factor, nx // factor, factor)
    return blocks.mean(axis=(1, 3))


def read_accum(
    valid: datetime, hours: int, data: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return latitudes, longitudes and precipitation in inches, averaged to about 4 km."""
    import cfgrib

    path = existing(_path(data, valid, hours))
    dataset = cfgrib.open_dataset(str(path), backend_kwargs={"indexpath": ""})
    (name,) = dataset.data_vars
    values = dataset[name].values
    precip = coarsen(np.where(values < 0, np.nan, values)) / MM_PER_INCH
    ny, nx = precip.shape
    lats = dataset["latitude"].values[: ny * COARSEN].reshape(ny, COARSEN).mean(axis=1)
    lons = dataset["longitude"].values[: nx * COARSEN].reshape(nx, COARSEN).mean(axis=1)
    return lats, np.where(lons > 180, lons - 360, lons), precip
