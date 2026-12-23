"""HRRR and GFS precipitation type flags and accumulated precipitation, from AWS."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import requests

from wx_models.categories import FREEZING_RAIN, ICE_PELLETS, RAIN, SNOW
from wx_models.files import existing, save

MM_PER_INCH = 25.4
# Global grids are cut to this area: south, north, west, east.
AREA = (18, 56, -136, -58)

# Category -> (GRIB index name, cfgrib variable name)
PTYPE_FIELDS = {
    RAIN: ("CRAIN", "crain"),
    SNOW: ("CSNOW", "csnow"),
    FREEZING_RAIN: ("CFRZR", "cfrzr"),
    ICE_PELLETS: ("CICEP", "cicep"),
}


@dataclass(frozen=True)
class Model:
    name: str
    url: str
    run_interval: int  # hours between runs
    max_fxx: int
    long_max_fxx: int  # longest forecast, from the 00, 06, 12 and 18 UTC runs
    match_km: float  # how far a station may be from its nearest grid point
    hourly_to: int  # after this, output is every 3 hours

    def has(self, valid: datetime, fxx: int) -> bool:
        """Whether this model makes a forecast of this length for this time."""
        hour = (valid - timedelta(hours=fxx)).hour
        longest = self.long_max_fxx if hour % 6 == 0 else self.max_fxx
        has_output = fxx <= self.hourly_to or fxx % 3 == 0
        return hour % self.run_interval == 0 and 1 <= fxx <= longest and has_output


MODELS = {
    "hrrr": Model(
        name="HRRR",
        url="https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{run:%Y%m%d}/conus/"
        "hrrr.t{run:%H}z.wrfsfcf{fxx:02d}.grib2",
        run_interval=1,
        max_fxx=18,
        long_max_fxx=48,
        match_km=5,
        hourly_to=48,
    ),
    "gfs": Model(
        name="GFS",
        url="https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{run:%Y%m%d}/{run:%H}/atmos/"
        "gfs.t{run:%H}z.pgrb2.0p25.f{fxx:03d}",
        run_interval=6,
        max_fxx=384,
        long_max_fxx=384,
        match_km=20,
        hourly_to=120,
    ),
}


def byte_range(index: str, field: str) -> str:
    """Return the HTTP range of a field, such as ``CRAIN:surface:6 hour fcst``.

    Short GFS forecasts list the same accumulation twice. The first is used.
    """
    lines = index.strip().splitlines()
    match = next((i for i, line in enumerate(lines) if f":{field}:" in line), None)
    if match is None:
        raise ValueError(f"{field!r} is not in the GRIB index")
    start = int(lines[match].split(":")[1])
    # Fields packed in one message share an offset, so look for the next larger one.
    later = (int(line.split(":")[1]) for line in lines[match + 1 :])
    end = next((offset - 1 for offset in later if offset > start), "")
    return f"bytes={start}-{end}"


def _path(data: Path, model: str, valid: datetime, fxx: int, product: str) -> Path:
    run = valid - timedelta(hours=fxx)
    return data / f"{model}_{product}_{run:%Y%m%d_%H}z_f{fxx:03d}.grib2"


def _download(
    model: str, valid: datetime, fxx: int, product: str, fields: Sequence[str], data: Path
) -> Path:
    """Save only the named fields, not the whole file. Reuse the file if present."""
    path = _path(data, model, valid, fxx, product)
    if path.exists():
        return path
    url = MODELS[model].url.format(run=valid - timedelta(hours=fxx), fxx=fxx)
    index = requests.get(url + ".idx", timeout=30)
    index.raise_for_status()
    messages = []
    for value in [byte_range(index.text, field) for field in fields]:
        response = requests.get(url, headers={"Range": value}, timeout=60)
        response.raise_for_status()
        if response.status_code != 206:
            raise RuntimeError(f"Server ignored the byte range for {url}")
        messages.append(response.content)
    return save(path, b"".join(messages))


def download_ptype(model: str, valid: datetime, fxx: int, data: Path) -> Path:
    fields = [f"{name}:surface:{fxx} hour fcst" for name, _ in PTYPE_FIELDS.values()]
    return _download(model, valid, fxx, "ptype", fields, data)


def download_accum(model: str, valid: datetime, fxx: int, data: Path) -> Path:
    """Download the run-total precipitation, which covers *fxx* hours."""
    period = f"0-{fxx // 24} day" if fxx % 24 == 0 else f"0-{fxx} hour"
    return _download(model, valid, fxx, "accum", [f"APCP:surface:{period} acc fcst"], data)


def _read(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Return 2-D latitudes and longitudes, and each field by its cfgrib name."""
    import cfgrib

    fields = {}
    lats = lons = None
    for dataset in cfgrib.open_datasets(str(existing(path)), backend_kwargs={"indexpath": ""}):
        lats, lons = dataset["latitude"].values, dataset["longitude"].values
        fields.update({str(name): dataset[name].values for name in dataset.data_vars})
    lons = np.where(lons > 180, lons - 360, lons)
    if lats.ndim == 1:
        south, north, west, east = AREA
        rows = (lats >= south) & (lats <= north)
        columns = (lons >= west) & (lons <= east)
        fields = {name: values[np.ix_(rows, columns)] for name, values in fields.items()}
        lons, lats = np.meshgrid(lons[columns], lats[rows])
    return lats, lons, fields


def read_ptype(
    model: str, valid: datetime, fxx: int, data: Path
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Return latitudes, longitudes and a boolean array for each category."""
    lats, lons, fields = _read(_path(data, model, valid, fxx, "ptype"))
    flags = {category: fields[short] == 1 for category, (_, short) in PTYPE_FIELDS.items()}
    return lats, lons, flags


def read_accum(
    model: str, valid: datetime, fxx: int, data: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return latitudes, longitudes and precipitation in inches."""
    lats, lons, fields = _read(_path(data, model, valid, fxx, "accum"))
    return lats, lons, fields["tp"] / MM_PER_INCH
