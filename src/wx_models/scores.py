"""Keep scores of the models, which add up over many days."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timedelta
from functools import cache
from operator import itemgetter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import uniform_filter

from wx_models import areas, asos, bands, models, mrms
from wx_models.categories import RAIN
from wx_models.files import save
from wx_models.verify import GridMatcher, count_types

FILE = "scores.jsonl"
# Scores of the maps on the page, over all the hours that each shows. Kept as long as the maps.
MAPS_FILE = "map_scores.jsonl"
TIME = "%Y%m%d_%H"
# Of how scores are made. Raise it when a change makes new ones differ from old ones, as only
# those of this version are added up. Records from before it was saved are version 1.
VERSION = 1
SUMMARY_DAYS = 30
# A score needs this many boxes or station reports, and its 95% range this many days with some.
LEAST_CASES = 20
LEAST_DAYS = 10
RESAMPLES = 4000
# Amounts are for the end of each forecast, so that long and short ones cover the same hours.
PERIOD_HOURS = 6
# Rain is also scored without the lightest model rain, which stations seldom report. In mm per
# hour. HRRR saves rates in steps of 0.36, so for HRRR this means about 0.18 or more.
STEADY_RATE = 0.25
THRESHOLDS = (0.01, 0.1, 0.5, 1)  # inches
# Both models and MRMS are averaged to the same boxes, so that none gains from a finer grid.
BOX = 0.25  # degrees
SOUTH, WEST, ROWS, COLUMNS = 24, -125, 104, 236
# A forecast is compared with what fell within 2 boxes, which is about 40 miles.
NEIGHBORHOOD = 5
# Parts of the lower 48 states with scores of their own: south, north, west, east. The West
# reaches to the eastern border of Colorado.
PARTS = {"west": (24, 50, -125, -102.05), "colorado": (37, 41, -109.05, -102.05)}
REGIONS = ("us", *PARTS)
# The country is also split into areas, and the West into bands, which are saved like regions.
# Only for some lengths, as they are many.
SPLIT_LENGTHS = (6, 12, 24, 48, 72, 120)
WORKERS = 4


def _inside(region: str, lats, lons) -> np.ndarray:
    if region not in PARTS:
        return np.ones(np.shape(lats), dtype=bool)
    south, north, west, east = PARTS[region]
    return (lats >= south) & (lats <= north) & (lons >= west) & (lons <= east)


def in_region(region: str, stations: pd.DataFrame) -> np.ndarray:
    """Return which stations count for a region's scores."""
    return np.asarray(_inside(region, stations["lat"], stations["lon"]))


def _centers() -> list[np.ndarray]:
    """Return the longitudes and latitudes of the middles of the boxes."""
    return np.meshgrid(
        WEST + BOX * (np.arange(COLUMNS) + 0.5), SOUTH + BOX * (np.arange(ROWS) + 0.5)
    )


@cache
def regions() -> dict[str, np.ndarray]:
    """Return which boxes are on land in the lower 48 states, and in each part."""
    import shapely

    lons, lats = _centers()
    land = shapely.contains_xy(shapely.union_all(list(areas.states().values())), lons, lats)
    return {region: land & _inside(region, lats, lons) for region in REGIONS}


@cache
def _area_boxes() -> dict[str, np.ndarray]:
    lons, lats = _centers()
    return areas.split_boxes(lats, lons)


def _regions_for(fxx: int, for_maps: bool) -> tuple[str, ...]:
    """Return the regions that a forecast is scored in, with the areas and bands."""
    split = not for_maps and fxx in SPLIT_LENGTHS
    return (*REGIONS, *areas.NAMES, *bands.NAMES) if split else REGIONS


class _Bands:
    """Find which boxes and stations are in each band of the West."""

    def __init__(self, data: Path):
        self._lats, self._lons, self._meters = models.read_ground(data)
        lons, lats = _centers()
        meters = to_boxes(self._lats, self._lons, self._meters)
        self.boxes = bands.split(lats, lons, meters, regions()["west"] & np.isfinite(meters))

    def stations(self, stations: pd.DataFrame) -> dict[str, np.ndarray]:
        index, _ = GridMatcher(self._lats, self._lons).nearest(stations["lat"], stations["lon"])
        meters = self._meters.ravel()[index]
        inside = in_region("west", stations)
        return bands.split(stations["lat"], stations["lon"], meters, inside)


def to_boxes(lats: np.ndarray, lons: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Average a field to the boxes. Boxes with a missing value or no points are missing."""
    row = np.floor((lats - SOUTH) / BOX).astype(int)
    column = np.floor((lons - WEST) / BOX).astype(int)
    inside = (row >= 0) & (row < ROWS) & (column >= 0) & (column < COLUMNS)
    box = row[inside] * COLUMNS + column[inside]
    count = np.bincount(box, minlength=ROWS * COLUMNS)
    total = np.bincount(box, weights=values[inside], minlength=ROWS * COLUMNS)
    mean = np.divide(total, count, out=np.full(count.size, np.nan), where=count > 0)
    return mean.reshape(ROWS, COLUMNS)


def score_amounts(
    forecast: np.ndarray, observed: np.ndarray, masks: dict[str, np.ndarray]
) -> dict[str, dict]:
    """Return sums for each region that can be added to those of other times.

    *error* and *worst* give the fractions skill score, 1 - error / worst. It compares the
    share of the neighborhood that gets an amount, so that a near miss counts as partly right.
    """
    known = masks["us"] & np.isfinite(forecast) & np.isfinite(observed)
    area = np.cos(np.radians(SOUTH + BOX * (np.arange(ROWS) + 0.5)))[:, None] * known
    nearby = uniform_filter(known.astype(float), NEIGHBORHOOD, mode="constant")
    # Boxes far from any known one hold only rounding errors, and are not used.
    nearby = np.where(known, nearby, 1)
    wet, shares = {}, {}
    for name, field in (("forecast", forecast), ("observed", observed)):
        for limit in THRESHOLDS:
            wet[name, limit] = known & (np.nan_to_num(field) >= limit)
            near = uniform_filter(wet[name, limit].astype(float), NEIGHBORHOOD, mode="constant")
            shares[name, limit] = near / nearby

    def total(values: np.ndarray, mask: np.ndarray) -> float:
        return round(float((np.nan_to_num(values) * area)[mask].sum()), 4)

    either = wet["forecast", THRESHOLDS[0]] | wet["observed", THRESHOLDS[0]]

    return {
        region: {
            "forecast": total(forecast, mask),
            "observed": total(observed, mask),
            "miss": total(np.where(either, np.abs(forecast - observed), 0), mask),
            "wet": total(either, mask),
            "levels": [
                {
                    "error": total((shares["forecast", x] - shares["observed", x]) ** 2, mask),
                    "worst": total(shares["forecast", x] ** 2 + shares["observed", x] ** 2, mask),
                    "forecast": int(wet["forecast", x][mask].sum()),
                    "observed": int(wet["observed", x][mask].sum()),
                }
                for x in THRESHOLDS
            ],
        }
        for region, mask in masks.items()
    }


def score_steady_rain(flags: dict, rate: np.ndarray, matcher: GridMatcher, stations) -> dict:
    """Count rain reports and forecasts, without forecasts of very light rain."""
    counts = count_types({**flags, RAIN: flags[RAIN] & (rate >= STEADY_RATE)}, matcher, stations)
    return {
        "right": int(counts[1, 1]),
        "forecast": int(counts[:, 1].sum()),
        "reported": int(counts[1].sum()),
    }


def cases(
    model: str, valid: datetime, lengths: Iterable[int], for_maps: bool = False
) -> list[tuple[str, int]]:
    """List what a model can be scored on at one time: amounts or types, and how far ahead.

    On maps, a longer forecast can stand in for the types of one that no run fits.
    """
    if for_maps:
        leads = {fxx: models.lead(model, valid, fxx) for fxx in lengths}
        return [("amounts", fxx) for fxx, lead in leads.items() if lead] + [
            ("types", lead) for lead in dict.fromkeys(leads.values()) if lead
        ]
    return [("amounts", fxx) for fxx in lengths if models.lead(model, valid, fxx)] + [
        ("types", fxx) for fxx in lengths if models.MODELS[model].has(valid, fxx)
    ]


def _current(records: list[dict]) -> list[dict]:
    """Return the records that were made the way that scores are made now."""
    return [record for record in records if record.get("version", 1) == VERSION]


def _key(record: dict) -> tuple:
    return record["model"], record["valid"], record["kind"], record["fxx"]


def _hours(fxx: int, for_maps: bool) -> int:
    """Return over how many hours the amounts of a forecast are scored."""
    return fxx if for_maps else min(fxx, PERIOD_HOURS)


def _score(
    model: str, valid: datetime, todo: list[tuple[str, int]], data: Path, for_maps: bool = False
) -> tuple[list[dict], list[str]]:
    """Return a record for each case and region, and what went wrong."""
    records, problems, observed = [], [], {}
    matcher = stations = at = split = None
    if any(len(_regions_for(fxx, for_maps)) > len(REGIONS) for _, fxx in todo):
        try:
            split = _Bands(data)
        except (OSError, RuntimeError, ValueError) as error:
            problems.append(f"{model} in bands of the West for {valid:{TIME}}z: {error}")
    for kind, fxx in todo:
        wanted = _regions_for(fxx, for_maps)
        if not split:
            wanted = [region for region in wanted if region not in bands.NAMES]
        try:
            if kind == "amounts":
                hours = _hours(fxx, for_maps)
                if hours not in observed:
                    lats, lons, amount = mrms.read_accum(valid, hours, data)
                    lons, lats = np.meshgrid(lons, lats)
                    observed[hours] = to_boxes(lats, lons, amount)
                field = to_boxes(*models.read_accum(model, valid, hours, data, fxx))
                masks = regions() | _area_boxes() | (split.boxes if split else {})
                chosen = {region: masks[region] for region in wanted}
                found = score_amounts(field, observed[hours], chosen)
            else:
                lats, lons, flags = models.read_ptype(model, valid, fxx, data)
                if stations is None:
                    stations = asos.read(valid, data)
                    matcher = GridMatcher(lats, lons, models.MODELS[model].match_km)
                    at = {region: in_region(region, stations) for region in REGIONS}
                    at |= areas.split_stations(stations["lat"], stations["lon"])
                    at |= split.stations(stations) if split else {}
                chosen = {region: stations[at[region]] for region in wanted}
                found = {
                    region: {"counts": count_types(flags, matcher, some).tolist()}
                    for region, some in chosen.items()
                }
                if not for_maps:
                    rate = models.read_intensity(model, valid, fxx, data)
                    for region, some in chosen.items():
                        found[region]["steady_rain"] = score_steady_rain(flags, rate, matcher, some)
        except (OSError, RuntimeError, ValueError) as error:
            problems.append(f"{model} {kind} at {fxx} h for {valid:{TIME}}z: {error}")
            continue
        key = {"version": VERSION, "model": model, "valid": f"{valid:{TIME}}"}
        key |= {"kind": kind, "fxx": fxx}
        records += [{**key, "region": region, **values} for region, values in found.items()]
    return records, problems


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def gaps(records: list[dict]) -> dict[str, list[tuple]]:
    """Return the latest times that lack scores for good, with the model, kind and length of each.

    A score is missing if there are earlier and later ones like it. Those of the last day are
    left out, as refreshes still try to make them.
    """
    if not records:
        return {}
    have = {}
    for record in records:
        model, valid, kind, fxx = _key(record)
        have.setdefault((model, kind, fxx), set()).add(valid)
    newest = datetime.strptime(max(record["valid"] for record in records), TIME)
    found = {}
    for case, valids in have.items():
        first = datetime.strptime(min(valids), TIME)
        valid = max(first, newest - timedelta(days=SUMMARY_DAYS))
        last = min(datetime.strptime(max(valids), TIME), newest - timedelta(days=1))
        while valid < last:
            if f"{valid:{TIME}}" not in valids:
                found.setdefault(f"{valid:{TIME}}", []).append(case)
            valid += timedelta(hours=PERIOD_HOURS)
    return dict(sorted(found.items()))


def update(
    pairs: Iterable[tuple[datetime, int]],
    data: Path,
    path: Path,
    for_maps: bool = False,
) -> bool:
    """Score forecasts that were not scored yet, by valid time and length, and add them to a file.

    The maps' data must be there. What else is needed is downloaded. With *for_maps*, amounts
    are scored over all the hours of a forecast, and other times are removed from the file.
    """
    lengths = {}
    for valid, fxx in pairs:
        lengths.setdefault(valid, []).append(fxx)
    records = read(path)
    if for_maps:
        shown = {f"{valid:{TIME}}" for valid in lengths}
        records = [record for record in _current(records) if record["valid"] in shown]
    # A region that was added later is scored for times that the others already have.
    known = {(*_key(record), record["region"]) for record in _current(records)}
    jobs = []
    for valid, some in lengths.items():
        for model in models.MODELS:
            todo = [
                (kind, fxx)
                for kind, fxx in cases(model, valid, some, for_maps)
                if any(
                    (model, f"{valid:{TIME}}", kind, fxx, region) not in known
                    for region in _regions_for(fxx, for_maps)
                )
            ]
            if todo:
                jobs.append((model, valid, todo))

    def download(job: tuple) -> None:
        kind, *rest = job
        try:
            {
                "ground": models.download_ground,
                "mrms": mrms.download_accum,
                "amounts": models.download_accum,
                "types": models.download_intensity,
            }[kind](*rest)
        except (OSError, RuntimeError, ValueError):
            pass  # reported when it is read

    hours = {(valid, _hours(fxx, for_maps)) for _, valid, todo in jobs for _, fxx in todo}
    wanted = [("mrms", valid, length, data) for valid, length in sorted(hours)]
    wanted += [
        ("amounts", model, valid, _hours(fxx, for_maps), data, fxx)
        for model, valid, todo in jobs
        for kind, fxx in todo
        if kind == "amounts"
    ]
    if not for_maps:
        wanted += [("ground", valid, data) for valid in sorted(lengths)[-1:]]
        wanted += [
            ("types", model, valid, fxx, data)
            for model, valid, todo in jobs
            for kind, fxx in todo
            if kind == "types"
        ]
    problems = []
    if jobs:
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(download, wanted))
        regions()  # may download the outlines, once
        with ProcessPoolExecutor(min(WORKERS, len(jobs))) as pool:
            for future in [pool.submit(_score, *job, data, for_maps) for job in jobs]:
                new, wrong = future.result()
                records += [r for r in new if (*_key(r), r["region"]) not in known]
                problems += wrong
    if jobs or for_maps:
        save(path, "".join(f"{json.dumps(record)}\n" for record in records).encode())
    for problem in problems:
        print(f"Not scored: {problem}", file=sys.stderr)
    if not for_maps:
        for valid, missing in gaps(_current(records)).items():
            print(f"Gap in the scores: {valid}z lacks {len(missing)}", file=sys.stderr)
    return not problems


@cache
def _draws(days: int) -> np.ndarray:
    """Return how often each day is drawn in each resample."""
    return np.random.default_rng(0).multinomial(days, np.full(days, 1 / days), size=RESAMPLES)


def _interval(samples: np.ndarray, days: int) -> tuple[float, float]:
    """Return the 95% range of resampled values.

    With few days, resampling gives a range that is too narrow. The cutoffs are moved
    outward by as much as Student's t is wider than a normal distribution.
    """
    tail = stats.norm.cdf(np.sqrt(days / (days - 1)) * stats.t.ppf(0.025, days - 1))
    low, high = np.nanquantile(samples, [tail, 1 - tail])
    return float(low), float(high)


class _Ratio:
    """A score that is one sum divided by another, both added up over days.

    *cases* counts what it rests on each day, such as station reports. Whole days are
    resampled, as places and hours in one storm are not independent.
    """

    def __init__(self, top, bottom, cases, flip: bool = False):
        self.top, self.bottom = np.array(top, dtype=float), np.array(bottom, dtype=float)
        self.cases, self.flip = np.array(cases), flip
        self.days = int((self.cases > 0).sum())

    def _divide(self, top, bottom):
        ratio = np.divide(top, bottom, out=np.full(np.shape(top), np.nan), where=bottom > 0)
        return 1 - ratio if self.flip else ratio

    def _samples(self) -> np.ndarray:
        draws = _draws(self.top.size)
        return self._divide(draws @ self.top, draws @ self.bottom)

    def _has_range(self) -> bool:
        return self.days >= LEAST_DAYS and self.cases.sum() >= LEAST_CASES

    def beats(self, other: _Ratio) -> bool:
        """Whether this is higher on the same days, by more than chance would explain."""
        if not (self._has_range() and other._has_range()):
            return False
        gain = self._samples() - other._samples()
        return _interval(gain, min(self.days, other.days))[0] > 0

    def summary(self) -> dict:
        found = {"cases": int(self.cases.sum()), "days": self.days, "value": None}
        if found["cases"] >= LEAST_CASES:
            value = self._divide(self.top.sum(), self.bottom.sum())
            found["value"] = round(float(value), 4) if np.isfinite(value) else None
        if self._has_range():
            low, high = _interval(self._samples(), self.days)
            if low < high:  # days that are all the same say nothing about the range
                found["low"], found["high"] = round(low, 4), round(high, 4)
        return found


def _ratios(kind: str, days: list[list[dict]]) -> dict[str, list[_Ratio]]:
    """Return the scores for one region, model and length, from its records by day."""

    def daily(value) -> list:
        return [sum(value(record) for record in day) for day in days]

    if kind == "amounts":
        levels = {
            name: np.array(daily(lambda r, name=name: np.array([x[name] for x in r["levels"]])))
            for name in ("error", "worst", "observed")
        }
        total = [daily(lambda r, name=name: r[name]) for name in ("forecast", "observed")]
        columns = zip(*(values.T for values in levels.values()))
        return {
            "total": [_Ratio(*total, levels["observed"][:, 0])],
            "placement": [_Ratio(*column, flip=True) for column in columns],
        }
    counts = np.array(daily(lambda r: np.array(r["counts"])))
    types = range(1, counts.shape[1])
    reported, forecast = counts.sum(axis=2), counts.sum(axis=1)
    # Records from before 2026-12-26 lack this, and add nothing to it.
    steady = {
        name: daily(lambda r, name=name: r.get("steady_rain", {}).get(name, 0))
        for name in ("right", "forecast", "reported")
    }
    either = reported + forecast - counts.diagonal(axis1=1, axis2=2)
    return {
        "caught": [_Ratio(counts[:, i, i], reported[:, i], reported[:, i]) for i in types],
        "right": [_Ratio(counts[:, i, i], forecast[:, i], forecast[:, i]) for i in types],
        "steady_caught": [_Ratio(steady["right"], steady["reported"], steady["reported"])],
        "steady_right": [_Ratio(steady["right"], steady["forecast"], steady["forecast"])],
        "overlap": [_Ratio(counts[:, i, i], either[:, i], either[:, i]) for i in types],
    }


def _values(record: dict, names: Iterable[str]) -> list[float | None]:
    """Return the scores of a single forecast, or None where there was too little to judge."""
    ratios = _ratios(record["kind"], [[record]])
    return [part.summary()["value"] for name in names for part in ratios[name]]


def cards(path: Path) -> dict:
    """Return the scores of each map, by region, kind, model, valid time and length."""
    found = {}
    for record in _current(read(path)):
        keys = [record[name] for name in ("region", "kind", "model", "valid")]
        if record["kind"] == "amounts":
            values = _values(record, ("total", "placement"))
            enough = record["wet"] and values[0] is not None
            values.append(round(record["miss"] / record["wet"], 4) if enough else None)
        else:
            values = _values(record, ("caught", "right"))
        place = found
        for key in keys:
            place = place.setdefault(key, {})
        place[record["fxx"]] = values
    return found


def _each(records: list[dict]) -> dict:
    """Return the scores of single forecasts: by region, model and length, one per valid time."""
    valids = sorted({record["valid"] for record in records})
    found = {"valids": valids, "amounts": {}, "types": {}}
    for record in records:
        if record["region"] not in (*REGIONS, *areas.NAMES):
            continue
        amounts = record["kind"] == "amounts"
        series = (
            found[record["kind"]]
            .setdefault(record["region"], {})
            .setdefault(record["model"], {})
            .setdefault(record["fxx"], [None] * len(valids))
        )
        values = _values(record, ("total", "placement") if amounts else ("overlap",))
        if any(value is not None for value in values):
            series[valids.index(record["valid"])] = values
    return found


def _day(record: dict) -> str:
    """Return the UTC day that a record's precipitation fell on."""
    end = datetime.strptime(record["valid"], TIME)
    return f"{end - timedelta(hours=PERIOD_HOURS):%Y%m%d}"


def _fair_steady_rain(records: list[dict]) -> list[dict]:
    """Leave out scores of steady rain where the other model was scored without them."""
    case = itemgetter("kind", "valid", "fxx")
    without = {case(r) for r in records if r["kind"] == "types" and "steady_rain" not in r}
    return [
        {name: value for name, value in r.items() if name != "steady_rain"}
        if case(r) in without
        else r
        for r in records
    ]


def summarize(path: Path, days: int = SUMMARY_DAYS) -> dict | None:
    """Add up the latest scores for each region, model and forecast length.

    At lengths that both models have, only times with scores for both count, so that
    neither gets easier weather. *better* says that a model beats the other one there.
    """
    records = _current(read(path))
    if not records:
        return None
    last = datetime.strptime(max(record["valid"] for record in records), TIME)
    first = f"{last - timedelta(days=days):{TIME}}"
    records = [record for record in records if record["valid"] > first]
    records = _fair_steady_rain(records)
    have, groups = {}, {}
    for record in records:
        case = have.setdefault((record["kind"], record["fxx"]), {})
        case.setdefault(record["model"], set()).add(record["valid"])
    for record in records:
        fair = set.intersection(*have[record["kind"], record["fxx"]].values())
        if record["valid"] in fair:
            group = groups.setdefault((record["kind"], record["region"], record["fxx"]), {})
            by_day = group.setdefault(record["model"], {})
            by_day.setdefault(_day(record), []).append(record)
    summary = {"amounts": {}, "types": {}}
    for (kind, region, fxx), group in groups.items():
        ratios = {
            model: _ratios(kind, [by_day[day] for day in sorted(by_day)])
            for model, by_day in group.items()
        }
        for model, scored in ratios.items():
            found = {"times": sum(len(day) for day in group[model].values())}
            others = [ratios[other] for other in ratios if other != model]
            for name, parts in scored.items():
                found[name] = [part.summary() for part in parts]
                # A total is best when it is neither too high nor too low.
                if name != "total":
                    for i, part in enumerate(parts):
                        found[name][i]["better"] = any(part.beats(o[name][i]) for o in others)
            if kind == "types":
                tables = [np.array(r["counts"]) for day in group[model].values() for r in day]
                found["counts"] = sum(tables).tolist()
                found["steady_times"] = sum(
                    "steady_rain" in r for day in group[model].values() for r in day
                )
            summary[kind].setdefault(region, {}).setdefault(model, {})[fxx] = found
    valids = sorted({record["valid"] for record in records})
    return {
        "first": valids[0],
        "last": valids[-1],
        "times": len(valids),
        "days": len({_day(record) for record in records}),
        "gaps": list(gaps(records)),
        "least": {"cases": LEAST_CASES, "days": LEAST_DAYS},
        "thresholds": THRESHOLDS,
        "steady_rate": STEADY_RATE,
        "split_lengths": SPLIT_LENGTHS,
        "bands": bands.EDGES,
        "map": areas.outlines(),
        "each": _each(records),
        **summary,
    }
