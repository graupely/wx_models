"""HRRR and GFS precipitation type, accumulation, pressure and temperature, from AWS."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from wx_models import web
from wx_models.categories import FREEZING_RAIN, ICE_PELLETS, RAIN, SNOW
from wx_models.files import existing, save

MM_PER_INCH = 25.4
HOUR = timedelta(hours=1)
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
    pressure: str  # GRIB index name of sea level pressure
    smooth: float  # grid points to smooth lines over, about 25 km
    grid: str = "+proj=latlong"  # the projection in which the grid is regular, for pyproj
    rate_url: str | None = None  # finer file to add up accumulation from, if any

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
        pressure="MSLMA",
        smooth=8,
        grid="+proj=lcc +lat_0=38.5 +lon_0=-97.5 +lat_1=38.5 +lat_2=38.5 +R=6371229",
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
        pressure="PRMSL",
        smooth=1,
        # 13 km. It has average rates, but no totals and no precipitation type.
        rate_url="https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{run:%Y%m%d}/{run:%H}/atmos/"
        "gfs.t{run:%H}z.sfluxgrbf{fxx:03d}.grib2",
    ),
}


def lead(model: str, valid: datetime, hours: int) -> int | None:
    """Return the length of the forecast that covers the *hours* before a time, if any.

    GFS starts every 6 hours, so no run may be as short as 1 or 3 hours. The end of the
    shortest one is used then.
    """
    longer = range(hours + 1, MODELS[model].run_interval + 1)
    return next((fxx for fxx in (hours, *longer) if MODELS[model].has(valid, fxx)), None)


def _there(url: str) -> bool:
    """Whether a forecast file and its index are ready."""
    return web.head(url + ".idx", timeout=30).ok


def latest_run(model: str, hours: int, now: datetime, every: int = 6) -> datetime:
    """Return the start of the newest run that has every forecast up to *hours*.

    Only runs that start at a multiple of *every* hours UTC are looked for.
    """
    run = now.replace(hour=now.hour // every * every, minute=0, second=0, microsecond=0)
    urls = [url for url in (MODELS[model].url, MODELS[model].rate_url) if url]
    for _ in range(5):
        # Files can arrive out of order, so the last one does not mean that all are there.
        # It is still looked for first, as it is usually what a new run is missing.
        lengths = [fxx for fxx in range(hours, 0, -1) if MODELS[model].has(run + fxx * HOUR, fxx)]
        if all(_there(url.format(run=run, fxx=hours)) for url in urls):
            files = [url.format(run=run, fxx=fxx) for url in urls for fxx in lengths]
            with ThreadPoolExecutor(16) as pool:
                if all(pool.map(_there, files)):
                    return run
        run -= timedelta(hours=every)
    raise ValueError(f"No complete {MODELS[model].name} run was found among the last 5")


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


def _download(url: str, fields: Sequence[str], path: Path) -> Path:
    """Save only the named fields, not the whole file. Reuse the file if present."""
    if path.exists():
        return path
    index = web.get(url + ".idx", timeout=30)
    index.raise_for_status()
    messages = []
    for value in [byte_range(index.text, field) for field in fields]:
        response = web.get(url, headers={"Range": value}, timeout=60)
        response.raise_for_status()
        if response.status_code != 206:
            raise RuntimeError(f"Server ignored the byte range for {url}")
        messages.append(response.content)
    return save(path, b"".join(messages))


def rate_blocks(fxx: int) -> list[tuple[int, int]]:
    """List the periods that average rates cover, such as 0-6 and 6-9 for 9 hours.

    The averaging starts again every 6 hours. Each block is in the file for its end.
    """
    return [(start, min(start + 6, fxx)) for start in range(0, fxx, 6)]


def download_ptype(model: str, valid: datetime, fxx: int, data: Path) -> Path:
    url = MODELS[model].url.format(run=valid - timedelta(hours=fxx), fxx=fxx)
    fields = [f"{name}:surface:{fxx} hour fcst" for name, _ in PTYPE_FIELDS.values()]
    return _download(url, fields, _path(data, model, valid, fxx, "ptype"))


def download_weather(model: str, valid: datetime, fxx: int, data: Path) -> Path:
    """Download sea level pressure, and what the freezing lines need."""
    url = MODELS[model].url.format(run=valid - timedelta(hours=fxx), fxx=fxx)
    names = (
        f"{MODELS[model].pressure}:mean sea level",
        "TMP:2 m above ground",
        "TMP:850 mb",
        "PRES:surface",
    )
    fields = [f"{name}:{fxx} hour fcst" for name in names]
    return _download(url, fields, _path(data, model, valid, fxx, "weather"))


def download_clouds(model: str, valid: datetime, fxx: int, data: Path) -> Path:
    """Download the total cloud cover at the valid time."""
    url = MODELS[model].url.format(run=valid - timedelta(hours=fxx), fxx=fxx)
    fields = [f"TCDC:entire atmosphere:{fxx} hour fcst"]
    return _download(url, fields, _path(data, model, valid, fxx, "clouds"))


def _total_field(fxx: int) -> str:
    """Return the index name of the precipitation over the whole forecast."""
    period = f"0-{fxx // 24} day" if fxx % 24 == 0 else f"0-{fxx} hour"
    return f"APCP:surface:{period} acc fcst"


def download_point(model: str, valid: datetime, fxx: int, data: Path) -> Path:
    """Download temperature, wind and precipitation, for charts at one place."""
    url = MODELS[model].url.format(run=valid - timedelta(hours=fxx), fxx=fxx)
    names = (
        "TMP:2 m above ground",
        "UGRD:10 m above ground",
        "VGRD:10 m above ground",
        "GUST:surface",
    )
    fields = [f"{name}:{fxx} hour fcst" for name in names] + [_total_field(fxx)]
    return _download(url, fields, _path(data, model, valid, fxx, "point"))


def _periods(model: str, valid: datetime, hours: int) -> tuple[datetime, int, int]:
    """Return the run that covers the hours before *valid*, and where they start and end."""
    end = lead(model, valid, hours)
    if end is None:
        raise ValueError(f"No {MODELS[model].name} run covers {hours} h to {valid:%Y-%m-%d %H} UTC")
    return valid - timedelta(hours=end), end - hours, end


def download_accum(model: str, valid: datetime, hours: int, data: Path) -> list[Path]:
    """Download what is needed for the precipitation over the *hours* before a time."""
    run, start, end = _periods(model, valid, hours)
    paths = []
    for fxx in (start, end) if start else (end,):
        paths += _download_total(model, run, fxx, data)
    return paths


def _download_total(model: str, run: datetime, fxx: int, data: Path) -> list[Path]:
    """Download what is needed for the precipitation since the start of a run."""
    rate_url = MODELS[model].rate_url
    if rate_url:
        return [
            _download(
                rate_url.format(run=run, fxx=end),
                [f"PRATE:surface:{start}-{end} hour ave fcst"],
                _path(data, model, run + timedelta(hours=end), end, "rate"),
            )
            for start, end in rate_blocks(fxx)
        ]
    url = MODELS[model].url.format(run=run, fxx=fxx)
    path = _path(data, model, run + timedelta(hours=fxx), fxx, "accum")
    return [_download(url, [_total_field(fxx)], path)]


def _read(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Return 2-D latitudes and longitudes, and each field by its cfgrib name."""
    import cfgrib

    fields = {}
    lats = lons = None
    with warnings.catch_warnings():
        # cfgrib triggers a notice about a future xarray default that makes no difference here.
        warnings.simplefilter("ignore", FutureWarning)
        datasets = cfgrib.open_datasets(str(existing(path)), backend_kwargs={"indexpath": ""})
    for dataset in datasets:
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
    model: str, valid: datetime, hours: int, data: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return latitudes, longitudes and precipitation in inches over the *hours* before a time."""
    run, start, end = _periods(model, valid, hours)
    lats, lons, total = _read_total(model, run, end, data)
    if start:
        # Rounding in the files can make this slightly less than nothing.
        total = np.maximum(total - _read_total(model, run, start, data)[2], 0)
    return lats, lons, total


def _read_total(
    model: str, run: datetime, fxx: int, data: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return latitudes, longitudes and precipitation in inches since the start of a run."""
    if MODELS[model].rate_url is None:
        path = _path(data, model, run + timedelta(hours=fxx), fxx, "accum")
        lats, lons, fields = _read(path)
        return lats, lons, fields["tp"] / MM_PER_INCH
    total = 0
    for start, end in rate_blocks(fxx):
        path = _path(data, model, run + timedelta(hours=end), end, "rate")
        lats, lons, fields = _read(path)
        (rate,) = fields.values()  # mm per second
        total = total + rate * (end - start) * 3600
    return lats, lons, total / MM_PER_INCH


def has_clouds(model: str, valid: datetime, fxx: int, data: Path) -> bool:
    return _path(data, model, valid, fxx, "clouds").exists()


def read_clouds(
    model: str, valid: datetime, fxx: int, data: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return latitudes, longitudes and the share of the sky that is cloudy, from 0 to 1."""
    lats, lons, fields = _read(_path(data, model, valid, fxx, "clouds"))
    (percent,) = fields.values()
    return lats, lons, percent / 100


def has_weather(model: str, valid: datetime, fxx: int, data: Path) -> bool:
    return _path(data, model, valid, fxx, "weather").exists()


def read_weather(
    model: str, valid: datetime, fxx: int, data: Path
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Return latitudes, longitudes, and smoothed fields for drawing lines.

    They are sea level pressure in millibars, and temperatures at 2 m and 850 mb in
    Celsius. Where the ground is above the 850 mb level, that temperature is missing.
    """
    lats, lons, fields = _read(_path(data, model, valid, fxx, "weather"))
    pressure = next(fields[name] for name in ("mslma", "prmsl") if name in fields)
    smooth = {
        name: gaussian_filter(values, MODELS[model].smooth)
        for name, values in {
            "pressure": pressure / 100,
            "2 m": fields["t2m"] - 273.15,
            "850 mb": fields["t"] - 273.15,
            "surface pressure": fields["sp"] / 100,
        }.items()
    }
    underground = smooth.pop("surface pressure") < 850
    smooth["850 mb"] = np.where(underground, np.nan, smooth["850 mb"])
    return lats, lons, smooth
