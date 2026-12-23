"""Clouds seen by the GOES-East satellite, from NOAA's archive on AWS.

Two products cover the lower 48 states every 5 minutes, at about 2 km below the
satellite. The infrared window channel (band 13) works day and night. The cloud mask
tells cold ground from cloud, which look alike in infrared.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from wx_models import web
from wx_models.files import existing, save

GOES_19_START = datetime(2025, 4, 7, 15, tzinfo=timezone.utc)  # GOES-16 was used before
PRODUCTS = {"infrared": ("ABI-L2-CMIPC", "C13"), "mask": ("ABI-L2-ACMC", "")}
MAX_WAIT = timedelta(minutes=16)  # after the valid time, in case a few scans are missing

_KEY = re.compile(r"<Key>([^<]+_s(\d{13})\d_[^<]+\.nc)</Key>")


def name(valid: datetime) -> str:
    return "GOES-19" if valid >= GOES_19_START else "GOES-16"


def _path(data: Path, valid: datetime, product: str) -> Path:
    return data / f"goes_{product}_{valid:%Y%m%d_%H}z.nc"


def download(valid: datetime, data: Path) -> list[Path]:
    """Save the first scan of the hour that starts at *valid*, with its cloud mask."""
    satellite = name(valid)
    bucket = f"https://noaa-{satellite.lower().replace('-', '')}.s3.amazonaws.com"
    paths = []
    for product, (folder, band) in PRODUCTS.items():
        path = _path(data, valid, product)
        paths.append(path)
        if path.exists():
            continue
        prefix = f"{folder}/{valid:%Y/%j/%H}/OR_{folder}-M6{band}_"
        listing = web.get(f"{bucket}/", params={"list-type": 2, "prefix": prefix}, timeout=30)
        listing.raise_for_status()
        # The names hold the start of the scan, so the first one sorts first.
        key, start = min(_KEY.findall(listing.text), default=("", ""), key=lambda found: found[1])
        if not key or _scan_time(start) - valid > MAX_WAIT:
            raise ValueError(f"There is no {satellite} {product} scan for {valid:%Y-%m-%d %H} UTC")
        response = web.get(f"{bucket}/{key}", timeout=90)
        response.raise_for_status()
        save(path, response.content)
    return paths


def _scan_time(digits: str) -> datetime:
    return datetime.strptime(digits, "%Y%j%H%M%S").replace(tzinfo=timezone.utc)


def available(valid: datetime, data: Path) -> bool:
    return all(_path(data, valid, product).exists() for product in PRODUCTS)


def read(
    valid: datetime, data: Path, lats: np.ndarray, lons: np.ndarray
) -> tuple[np.ndarray, datetime]:
    """Return cloud top temperatures in Celsius at some places, and the time of the scan.

    They are infinite where the sky is clear, and missing where the satellite has no data.
    """
    import pyproj
    import xarray as xr

    fields, order = {}, {"engine": "h5netcdf", "decode_times": False}
    with xr.open_dataset(existing(_path(data, valid, "infrared")), **order) as dataset:
        fields["kelvin"] = dataset["CMI"].values
        x, y = dataset["x"].values, dataset["y"].values
        view = dataset["goes_imager_projection"].attrs
        start = datetime.fromisoformat(dataset.attrs["time_coverage_start"][:19])
    with xr.open_dataset(existing(_path(data, valid, "mask")), **order) as dataset:
        fields["cloudy"] = dataset["BCM"].values

    height = view["perspective_point_height"]
    to_view = pyproj.Proj(
        proj="geos",
        h=height,
        lon_0=view["longitude_of_projection_origin"],
        a=view["semi_major_axis"],
        b=view["semi_minor_axis"],
        sweep=view["sweep_angle_axis"],
    )
    across, down = (np.array(metres) / height for metres in to_view(lons, lats))
    # The grid is evenly spaced, so the nearest pixel follows from the viewing angles.
    column = np.rint((across - x[0]) / ((x[-1] - x[0]) / (len(x) - 1)))
    row = np.rint((down - y[0]) / ((y[-1] - y[0]) / (len(y) - 1)))
    seen = (row >= 0) & (row < len(y)) & (column >= 0) & (column < len(x))
    at = np.where(seen, row, 0).astype(int), np.where(seen, column, 0).astype(int)
    cloudy = np.where(seen, fields["cloudy"][at], np.nan)  # 1, 0 or missing
    celsius = np.where(cloudy == 0, np.inf, fields["kelvin"][at] - 273.15)
    temperatures = np.where(np.isnan(cloudy), np.nan, celsius)
    return temperatures, start.replace(tzinfo=timezone.utc)
