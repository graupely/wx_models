"""MRMS precipitation: multi-sensor totals (Pass 2) and type, from the AWS archive."""

from __future__ import annotations

import gzip
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from wx_models import web
from wx_models.categories import CATEGORIES, RAIN, SNOW
from wx_models.files import existing, save

BASE_URL = "https://noaa-mrms-pds.s3.amazonaws.com/CONUS"
ACCUM_HOURS = (72, 48, 24, 12, 6, 3, 1)
MM_PER_INCH = 25.4
# Average 4 x 4 cells, taking the 0.01 degree grid to about 4 km, near HRRR's 3 km.
COARSEN = 4
# Values of the precipitation flag. It has none for freezing rain or ice pellets, which fall
# where it says rain or snow. Negative values are places that no radar covers.
FLAG_SNOW = 3


def file_url(valid: datetime, hours: int) -> str:
    product = f"MultiSensor_QPE_{hours:02d}H_Pass2_00.00"
    return f"{BASE_URL}/{product}/{valid:%Y%m%d}/MRMS_{product}_{valid:%Y%m%d-%H}0000.grib2.gz"


def _path(data: Path, valid: datetime, hours: int) -> Path:
    return data / f"mrms_accum_{valid:%Y%m%d_%H}z_{hours:02d}h.grib2"


def pieces(valid: datetime, hours: int) -> list[tuple[datetime, int]]:
    """Split a period into ones MRMS provides, such as 18 hours into 12 and 6."""
    result = []
    while hours:
        length = next(length for length in ACCUM_HOURS if length <= hours)
        result.append((valid, length))
        valid -= timedelta(hours=length)
        hours -= length
    return result


def download_accum(valid: datetime, hours: int, data: Path) -> list[Path]:
    paths = []
    for end, length in pieces(valid, hours):
        path = _path(data, end, length)
        if not path.exists():
            response = web.get(file_url(end, length), timeout=90)
            response.raise_for_status()
            save(path, gzip.decompress(response.content))
        paths.append(path)
    return paths


def coarsen(field: np.ndarray, factor: int = COARSEN) -> np.ndarray:
    """Average blocks of cells. A block with any missing cell is missing."""
    ny, nx = (size // factor * factor for size in field.shape)
    blocks = field[:ny, :nx].reshape(ny // factor, factor, nx // factor, factor)
    return blocks.mean(axis=(1, 3))


def _read(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return latitudes and longitudes of the coarser grid, and the values as they are."""
    import cfgrib

    existing(path)
    dataset = cfgrib.open_dataset(str(path), backend_kwargs={"indexpath": ""})
    (name,) = dataset.data_vars
    values = dataset[name].values
    ny, nx = (size // COARSEN for size in values.shape)
    lats = dataset["latitude"].values[: ny * COARSEN].reshape(ny, COARSEN).mean(axis=1)
    lons = dataset["longitude"].values[: nx * COARSEN].reshape(nx, COARSEN).mean(axis=1)
    return lats, np.where(lons > 180, lons - 360, lons), values


def read_accum(
    valid: datetime, hours: int, data: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return latitudes, longitudes and precipitation in inches, averaged to about 4 km."""
    parts = [_read(_path(data, end, length)) for end, length in pieces(valid, hours)]
    lats, lons, _ = parts[0]
    totals = (coarsen(np.where(values < 0, np.nan, values)) for _, _, values in parts)
    return lats, lons, sum(totals) / MM_PER_INCH


def ptype_url(valid: datetime) -> str:
    return (
        f"{BASE_URL}/PrecipFlag_00.00/{valid:%Y%m%d}/"
        f"MRMS_PrecipFlag_00.00_{valid:%Y%m%d-%H}0000.grib2.gz"
    )


def _ptype_path(data: Path, valid: datetime) -> Path:
    return data / f"mrms_ptype_{valid:%Y%m%d_%H}z.grib2"


def download_ptype(valid: datetime, data: Path) -> Path:
    path = _ptype_path(data, valid)
    if path.exists():
        return path
    response = web.get(ptype_url(valid), timeout=90)
    response.raise_for_status()
    return save(path, gzip.decompress(response.content))


def read_ptype(
    valid: datetime, data: Path
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Return 2-D latitudes and longitudes, and a boolean array for each category.

    A block of cells counts when precipitation covers half of it, as what most of that is.
    """
    lats, lons, values = _read(_ptype_path(data, valid))
    wet, snow = coarsen((values > 0).astype(float)), coarsen((values == FLAG_SNOW).astype(float))
    flags = {category: np.zeros(wet.shape, dtype=bool) for category in CATEGORIES}
    flags[SNOW] = (wet >= 0.5) & (snow >= wet / 2)
    flags[RAIN] = (wet >= 0.5) & ~flags[SNOW]
    lons, lats = np.meshgrid(lons, lats)
    return lats, lons, flags
