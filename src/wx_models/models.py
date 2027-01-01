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
LONG_RUN_INTERVAL = 6  # hours between the runs that go furthest ahead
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

    GFS and the long HRRR runs start every 6 hours, so there may be no run of exactly that
    length. Then the end of the next longer one is used.
    """
    close = range(hours, hours + LONG_RUN_INTERVAL)
    return next((fxx for fxx in close if MODELS[model].has(valid, fxx)), None)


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

    def fetch(value: str) -> bytes:
        response = web.get(url, headers={"Range": value}, timeout=60)
        response.raise_for_status()
        if response.status_code != 206:
            raise RuntimeError(f"Server ignored the byte range for {url}")
        return response.content

    with ThreadPoolExecutor(min(len(fields), 8)) as pool:
        messages = pool.map(fetch, [byte_range(index.text, field) for field in fields])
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


def download_intensity(model: str, valid: datetime, fxx: int, data: Path) -> Path:
    """Download how hard it precipitates at the valid time."""
    url = MODELS[model].url.format(run=valid - timedelta(hours=fxx), fxx=fxx)
    fields = [f"PRATE:surface:{fxx} hour fcst"]
    return _download(url, fields, _path(data, model, valid, fxx, "intensity"))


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


def _point_files(model: str, fxx: int) -> list[tuple[str, str, list[str]]]:
    """List the product, address and fields of the files needed for charts at one place.

    The finer GFS file follows the terrain better, but has no gusts.
    """
    names = ["TMP:2 m above ground", "UGRD:10 m above ground", "VGRD:10 m above ground"]
    fields = [f"{name}:{fxx} hour fcst" for name in names]
    gust = f"GUST:surface:{fxx} hour fcst"
    url, rate_url = MODELS[model].url, MODELS[model].rate_url
    if not rate_url:
        return [("point", url, [*fields, gust, _total_field(fxx)])]
    first, last = rate_blocks(fxx)[-1]
    rate = f"PRATE:surface:{first}-{last} hour ave fcst"
    return [("surface", rate_url, [*fields, rate]), ("gust", url, [gust])]


def download_point(model: str, valid: datetime, fxx: int, data: Path) -> list[Path]:
    """Download temperature, wind and precipitation, for charts at one place."""
    run = valid - timedelta(hours=fxx)
    return [
        _download(url.format(run=run, fxx=fxx), fields, _path(data, model, valid, fxx, product))
        for product, url, fields in _point_files(model, fxx)
    ]


def download_wind(model: str, valid: datetime, fxx: int, data: Path) -> Path:
    """Download the wind at 10 m, from the same grid as for charts at one place."""
    _, url, fields = _point_files(model, fxx)[0]
    winds = [field for field in fields if "GRD:10 m" in field]
    url = url.format(run=valid - timedelta(hours=fxx), fxx=fxx)
    return _download(url, winds, _path(data, model, valid, fxx, "wind"))


def _profile_files(model: str) -> list[tuple[str, str, list[int]]]:
    """List the product, address and pressure levels of the files that profiles need."""
    url = MODELS[model].url
    if model == "hrrr":
        return [("air", url.replace("wrfsfc", "wrfprs"), [*range(1000, 399, -25)])]
    # The second GFS file has the levels that the first one leaves out.
    first = [1000, 975, 950, 925, *range(900, 399, -50)]
    second = [*range(875, 424, -50)]
    return [("air", url, first), ("airb", url.replace("pgrb2.", "pgrb2b."), second)]


def download_profile(model: str, valid: datetime, fxx: int, data: Path) -> list[Path]:
    """Download temperature, humidity and what is in the air, from the ground to 400 mb."""
    names = ("TMP", "RH", "CLMR", "RWMR", "SNMR", "GRLE", "CIMIXR" if model == "hrrr" else "ICMR")
    ground = ("PRES:surface", "HGT:surface", "TMP:2 m above ground", "DPT:2 m above ground")
    run, paths = valid - timedelta(hours=fxx), []
    for product, url, levels in _profile_files(model):
        fields = [f"{name}:{level} mb" for level in levels for name in names]
        fields += ground if product == "air" else ()
        paths.append(
            _download(
                url.format(run=run, fxx=fxx),
                [f"{field}:{fxx} hour fcst" for field in fields],
                _path(data, model, valid, fxx, product),
            )
        )
    return paths


def ptype_path(model: str, valid: datetime, fxx: int, data: Path) -> Path:
    return _path(data, model, valid, fxx, "ptype")


def download_terrain(model: str, run: datetime, data: Path) -> list[Path]:
    """Download the height of the ground in each grid that ``download_point`` uses."""
    return [
        _download(
            url.format(run=run, fxx=1),
            ["HGT:surface:1 hour fcst"],
            _path(data, model, run + HOUR, 1, f"{product}terrain"),
        )
        for product, url, _ in _point_files(model, 1)
    ]


def _ground_path(data: Path) -> Path:
    return data / "hrrr_ground.grib2"  # without a date, so that it is kept


def download_ground(valid: datetime, data: Path) -> Path:
    """Download the height of the ground in HRRR, from any run as it stays the same."""
    url = MODELS["hrrr"].url.format(run=valid - HOUR, fxx=1)
    return _download(url, ["HGT:surface:1 hour fcst"], _ground_path(data))


def read_ground(data: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return HRRR's latitudes, longitudes and heights of the ground in meters."""
    lats, lons, fields = _read(_ground_path(data))
    return lats, lons, fields["orog"]


def _periods(
    model: str, valid: datetime, hours: int, length: int | None
) -> tuple[datetime, int, int]:
    """Return the run that covers the hours before *valid*, and where they start and end."""
    end = lead(model, valid, length or hours)
    if end is None:
        raise ValueError(f"No {MODELS[model].name} run covers {hours} h to {valid:%Y-%m-%d %H} UTC")
    return valid - timedelta(hours=end), end - hours, end


def _parts(model: str, start: int, end: int) -> list[tuple[int, int, int]]:
    """List the totals to add (1) or take away (-1), to cover *start* to *end* of a run."""
    blocks = rate_blocks if MODELS[model].rate_url else lambda fxx: [(0, fxx)] if fxx else []
    before, whole = blocks(start), blocks(end)
    return [(1, *block) for block in whole if block not in before] + [
        (-1, *block) for block in before if block not in whole
    ]


def download_accum(
    model: str, valid: datetime, hours: int, data: Path, length: int | None = None
) -> list[Path]:
    """Download what is needed for the precipitation over the *hours* before a time.

    It is from the forecast that is *length* hours long, or as long as the period.
    """
    run, start, end = _periods(model, valid, hours, length)
    rate_url = MODELS[model].rate_url
    return [
        _download(
            (rate_url or MODELS[model].url).format(run=run, fxx=last),
            [f"PRATE:surface:{first}-{last} hour ave fcst" if rate_url else _total_field(last)],
            _total_path(model, run, last, data),
        )
        for _, first, last in _parts(model, start, end)
    ]


def _total_path(model: str, run: datetime, fxx: int, data: Path) -> Path:
    product = "rate" if MODELS[model].rate_url else "accum"
    return _path(data, model, run + timedelta(hours=fxx), fxx, product)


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


def read_intensity(model: str, valid: datetime, fxx: int, data: Path) -> np.ndarray:
    """Return the precipitation rate in mm per hour, on the grid of the types."""
    _, _, fields = _read(_path(data, model, valid, fxx, "intensity"))
    (rate,) = fields.values()
    return rate * 3600


def read_accum(
    model: str, valid: datetime, hours: int, data: Path, length: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return latitudes, longitudes and precipitation in inches over the *hours* before a time."""
    run, start, end = _periods(model, valid, hours, length)
    total = 0
    for sign, first, last in _parts(model, start, end):
        lats, lons, fields = _read(_total_path(model, run, last, data))
        (amount,) = fields.values()
        if MODELS[model].rate_url:
            amount = amount * (last - first) * 3600  # from mm per second
        total = total + sign * amount
    # Rounding in the files can make a difference slightly less than nothing.
    return lats, lons, np.maximum(total, 0) / MM_PER_INCH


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
