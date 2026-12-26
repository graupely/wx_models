"""Vertical profiles of the models at stations, to show why a type was right or wrong."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

import eccodes
import numpy as np
import pandas as pd

from wx_models import asos, balloons, models
from wx_models.categories import CATEGORIES, OTHER, dominant
from wx_models.files import existing, save
from wx_models.station import MAX_HEIGHT_GAP, names
from wx_models.verify import GridMatcher

LENGTHS = (6, 12)  # hours of forecast, or the next longer one that a model has
NEAR_FREEZING = 3  # Celsius
MAX_BALLOON_KM = 60  # how far a sounding can be from the airport that it is shown for
WATER = {"cloud": "clwmr", "ice": "icmr", "rain": "rwmr", "snow": "snmr", "graupel": "grle"}
VERSION = 4  # of what is in a file. Older ones are made again.
GAS_CONSTANT, GRAVITY = 287.05, 9.80665

_TENTHS = re.compile(r" T([01])(\d{3})[01]\d{3}\b")
_WHOLE = re.compile(r" (M?)(\d\d)/(?:M?\d\d)?(?= |$)")


def path_for(output: Path, valid: datetime, fxx: int) -> Path:
    return output / f"profiles_{valid:%Y%m%d_%H}_f{fxx}.json"


def leads(valid: datetime, fxx: int) -> dict[str, int]:
    """Return the length of each model's forecast, the same as on its map."""
    return {model: models.lead(model, valid, fxx) for model in models.MODELS}


def temperature_in_metar(metar: str) -> float | None:
    """Return the temperature in Celsius, to a tenth of a degree if the remarks have it."""
    body, _, remarks = metar.partition(" RMK")
    if match := _TENTHS.search(remarks):
        return int(match[2]) / (-10 if match[1] == "1" else 10)
    match = _WHOLE.search(body)
    return int(match[2]) * (-1 if match[1] else 1) if match else None


def vapor_pressure(celsius: np.ndarray) -> np.ndarray:
    """Return the vapor pressure in mb at which air is saturated over water."""
    return 6.112 * np.exp(17.67 * celsius / (celsius + 243.5))


def _saturation(model: str, celsius: np.ndarray) -> np.ndarray:
    """Return the vapor pressure in mb that a model's relative humidity is a share of.

    HRRR's is over water. GFS's is over ice below -20 C, and shifts to water up to freezing.
    """
    water = vapor_pressure(celsius)
    if model == "hrrr":
        return water
    ice = 6.112 * np.exp(22.46 * celsius / (celsius + 272.62))
    share = np.clip((celsius + 20) / 20, 0, 1)
    return share * water + (1 - share) * ice


def dewpoint(celsius: np.ndarray, humidity: np.ndarray) -> np.ndarray:
    """Return the dewpoint in Celsius, from relative humidity in %. Bone dry air counts as 1%."""
    ratio = np.log(vapor_pressure(celsius) * np.clip(humidity, 1, 100) / 100 / 6.112)
    return 243.5 * ratio / (17.67 - ratio)


def wet_bulb(celsius: np.ndarray, humidity: np.ndarray, pressure: np.ndarray) -> np.ndarray:
    """Return the wet-bulb temperature in Celsius, from relative humidity in % and mb."""
    vapor = vapor_pressure(celsius) * np.clip(humidity, 0, 100) / 100
    low, high = celsius - 60, np.array(celsius, dtype=float)
    # Halving the range 25 times leaves far less than a hundredth of a degree.
    for _ in range(25):
        middle = (low + high) / 2
        excess = vapor_pressure(middle) - 6.6e-4 * (1 + 0.00115 * middle) * pressure * (
            celsius - middle
        )
        low, high = np.where(excess < vapor, middle, low), np.where(excess < vapor, high, middle)
    return (low + high) / 2


def heights(celsius: np.ndarray, humidity: np.ndarray, pressure: np.ndarray) -> np.ndarray:
    """Return how many meters each level is above the first, from the weight of the air."""
    vapor = vapor_pressure(celsius) * humidity / 100
    ratio = 0.622 * vapor / (pressure - vapor)
    virtual = (celsius + 273.15) * (1 + 0.61 * ratio)
    layers = GAS_CONSTANT / GRAVITY * (virtual[1:] + virtual[:-1]) / 2
    return np.concatenate([[0], np.cumsum(layers * np.log(pressure[:-1] / pressure[1:]))])


def _messages(path: Path) -> Iterable:
    with open(existing(path), "rb") as file:
        while (message := eccodes.codes_grib_new_from_file(file)) is not None:
            yield message
            eccodes.codes_release(message)


def _grid(path: Path) -> tuple[np.ndarray, np.ndarray]:
    message = next(iter(_messages(path)))
    lons = eccodes.codes_get_array(message, "longitudes")
    return eccodes.codes_get_array(message, "latitudes"), np.where(lons > 180, lons - 360, lons)


def _fields(
    paths: Iterable[Path], points: np.ndarray, only: str | None = None
) -> dict[tuple[str, int], np.ndarray]:
    """Return the values at some grid points, by field and level."""
    found = {}
    for path in paths:
        for message in _messages(path):
            name = eccodes.codes_get(message, "shortName")
            if name == "unknown" and eccodes.codes_get(message, "parameterNumber") == 82:
                name = "icmr"  # HRRR's cloud ice, which ecCodes has no name for
            key = name, eccodes.codes_get(message, "level")
            if only and key[0] != only:
                continue
            found[key] = eccodes.codes_get_values(message)[points]
    return found


def _point_by_height(
    ground: np.ndarray, lats: np.ndarray, lons: np.ndarray, place: tuple[float, float, float]
) -> int:
    """Return the point for the airport or a launch site by the same rule as for the chart."""
    lat, lon, height = place
    distance = np.hypot(lats - lat, (lons - lon) * np.cos(np.radians(lat)))
    around = np.argsort(distance)[:4]
    gap = np.abs(ground[around] - height)
    return around[0 if gap[0] <= MAX_HEIGHT_GAP else gap.argmin()]


def _profile(model: str, fields: dict[tuple[str, int], np.ndarray], i: int) -> dict:
    """Return one station's profile, from 2 m above the model's ground up."""
    surface = fields["sp", 0][i] / 100
    levels = sorted({level for name, level in fields if name == "t" and level < surface})[::-1]

    def column(name: str) -> np.ndarray:
        return np.array([fields[name, level][i] for level in levels])

    pressure = np.array([surface, *levels])
    celsius = np.array([fields["2t", 2][i], *column("t")]) - 273.15
    # HRRR's relative humidity at 2 m does not fit its own dewpoint there, so that is used.
    vapor = np.array(
        [
            vapor_pressure(fields["2d", 2][i] - 273.15),
            *(column("r") / 100 * _saturation(model, celsius[1:])),
        ]
    )
    humidity = np.minimum(100 * vapor / vapor_pressure(celsius), 100)
    profile = {
        "ground": round(float(fields["orog", 0][i])),
        "height": np.maximum(heights(celsius, humidity, pressure), 2).round().astype(int).tolist(),
        "temp": celsius.round(1).tolist(),
        "dew": dewpoint(celsius, humidity).round(1).tolist(),
        "wet": wet_bulb(celsius, humidity, pressure).round(1).tolist(),
    }
    for name, short in WATER.items():  # grams in each kilogram of air
        profile[name] = [None, *(column(short) * 1000).round(3).tolist()]
    return profile


def _sounding(levels: pd.DataFrame) -> dict:
    """Return a balloon's profile, from the ground up."""
    pressure, celsius, dew = (levels[name].to_numpy(float) for name in ("pressure", "temp", "dew"))
    humidity = 100 * vapor_pressure(dew) / vapor_pressure(celsius)
    return {
        "height": heights(celsius, humidity, pressure).round().astype(int).tolist(),
        "temp": celsius.round(1).tolist(),
        "dew": dew.round(1).tolist(),
        "wet": wet_bulb(celsius, humidity, pressure).round(1).tolist(),
    }


def _launches(valid: datetime, data: Path) -> pd.DataFrame:
    """Return the launch sites with a sounding for this time. The sounding is in *balloon*."""
    sites = balloons.sites().copy()
    try:
        found = balloons.read(valid, data)
    except FileNotFoundError:  # the profiles are made without them, and again at the next refresh
        return sites[:0].assign(balloon=None)
    sites = sites[sites.index.isin(found)]
    return sites.assign(balloon=[_sounding(found[wmo]) for wmo in sites.index])


def _stations(valid: datetime, data: Path, airport: str, place) -> pd.DataFrame:
    """Return the stations that reported precipitation, and the airport."""
    stations = asos.read(valid, data)
    stations["temp"] = [temperature_in_metar(metar) for metar in stations["metar"]]
    clear = [bool(types) and OTHER not in types for types in stations["types"]]
    home = stations["station"] == airport
    if place and not home.any():
        row = {"station": airport, "lat": place[0], "lon": place[1], "types": None, "temp": None}
        stations = pd.concat([stations, pd.DataFrame([row])], ignore_index=True)
        clear, home = [*clear, False], stations["station"] == airport
    return stations[np.array(clear) | home].reset_index(drop=True)


def _balloon_for(
    station: pd.Series, launches: pd.DataFrame, launched: bool, home: bool
) -> dict | None:
    """Return a launch site's sounding, or for the airport the closest one that is near it."""
    if not (launched or home) or launches.empty:
        return None
    east = (launches["lon"] - station["lon"]) * np.cos(np.radians(station["lat"]))
    km = 111.2 * np.hypot(launches["lat"] - station["lat"], east)
    if km.min() > MAX_BALLOON_KM:
        return None
    site = launches.loc[km.idxmin()]
    return {"name": site["name"], "km": round(km.min()), "ground": int(site["height"]), **site["balloon"]}


def _fingerprint(launches: pd.DataFrame) -> str:
    """Return a text that changes when a sounding is added or corrected."""
    soundings = dict(zip(launches["id"], launches["balloon"], strict=True))
    return hashlib.sha256(json.dumps(soundings).encode()).hexdigest()[:16]


def finished(path: Path, valid: datetime, data: Path) -> bool:
    """Whether this version of the profiles was made, with the balloon soundings there are now."""
    if not path.exists():
        return False
    content = json.loads(path.read_text())
    if content.get("version") != VERSION:
        return False
    launches = _launches(valid, data)
    return launches.empty or content.get("soundings") == _fingerprint(launches)


def add_names(path: Path) -> None:
    """Add the stations' names to the profiles, unless that was done. Without, the page has codes."""
    content = json.loads(path.read_text())
    if content.get("named", True):  # older files do not say, and have them
        return
    found = names([row["id"] for row in content["stations"] if not row["name"]])
    for row in content["stations"]:
        row["name"] = row["name"] or found.get(row["id"])
    content["named"] = True
    save(path, json.dumps(content, separators=(",", ":")).encode())


def make(
    valid: datetime,
    fxx: int,
    data: Path,
    output: Path,
    airport: str,
    place: tuple[float, float, float] | None,
) -> Path:
    """Save the profiles for one valid time and forecast length.

    They are for stations where a model had the wrong type, for those near freezing where both
    were right, for the airport and for weather balloon launch sites. *place* is the airport's
    latitude, longitude and height in meters.
    """
    from wx_models.plot import REGIONS, places_on_map

    launches = _launches(valid, data)
    stations = _stations(valid, data, airport, place)
    count = len(stations)
    sites = launches.rename(columns={"id": "station"})[["station", "lat", "lon"]]
    stations = pd.concat([stations, sites.assign(types=None, temp=None)], ignore_index=True)
    home = stations["station"] == airport
    reported = dominant(
        {c: np.array([c in (types or ()) for types in stations["types"]]) for c in CATEGORIES}
    )
    found = {}
    for model, hours in leads(valid, fxx).items():
        paths = models.download_profile(model, valid, hours, data)
        lats, lons = _grid(paths[0])
        points, _ = GridMatcher(lats, lons).nearest(stations["lat"], stations["lon"])
        ground = _fields(paths[:1], np.arange(lats.size), only="orog")["orog", 0]
        if place:
            points[np.flatnonzero(home)[0]] = _point_by_height(ground, lats, lons, place)
        for i, site in enumerate(launches.itertuples(), start=count):
            points[i] = _point_by_height(ground, lats, lons, (site.lat, site.lon, site.height))
        flags = _fields([models.ptype_path(model, valid, hours, data)], points)
        types = dominant(
            {c: flags[models.PTYPE_FIELDS[c][1], 0] == 1 for c in CATEGORIES}
        )
        found[model] = types, _fields(paths, points)

    wrong = np.any([types != reported for types, _ in found.values()], axis=0) & (reported > 0)
    near = np.abs(stations["temp"].astype(float)).to_numpy() <= NEAR_FREEZING
    launched = np.arange(len(stations)) >= count
    chosen = wrong | (near & (reported > 0)) | home.to_numpy() | launched
    places = {
        region: places_on_map(region, stations["lat"], stations["lon"])
        for region in REGIONS
    }
    rows = []
    for i in np.flatnonzero(chosen):
        station = stations.iloc[i]
        balloon = _balloon_for(station, launches, launched[i], home[i])
        known = station["types"] is not None and OTHER not in station["types"]
        rows.append(
            {
                "id": station["station"],
                "name": balloon["name"] if launched[i] else None,  # see add_names
                "type": int(reported[i]) if known else None,
                "temp": None if pd.isna(station["temp"]) else float(station["temp"]),
                "miss": bool(wrong[i]),
                "at": {name: spots[i] for name, spots in places.items() if spots[i]},
                **({"balloon": balloon} if balloon else {}),
                **{
                    model: {"type": int(types[i]), **_profile(model, fields, i)}
                    for model, (types, fields) in found.items()
                },
            }
        )
    content = {
        "version": VERSION,
        "airport": airport,
        "hours": leads(valid, fxx),
        "soundings": _fingerprint(launches),
        "named": False,
        "stations": rows,
    }
    text = json.dumps(content, separators=(",", ":"))
    return save(path_for(output, valid, fxx), text.encode())
