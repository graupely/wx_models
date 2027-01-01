"""Keep a set of maps up to date: the last day, checked, and the days ahead."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path

from wx_models import (
    asos,
    balloons,
    clock,
    models,
    mrms,
    profiles,
    satellite,
    scores,
    station,
    wind,
    wpc,
)
from wx_models.files import save
from wx_models.view import OVERLAYS, PLOT_NAME

AHEAD_HOURS = 120  # GFS is hourly until then
HRRR_HOURS = 48
PAST_STEP = 3  # hours between valid times
PAST_LENGTHS = (1, 3, 6, 12, 18, 24, 36, 48, 72, 96, 120, 168, 240)
PLOT_WORKERS = 4
DOWNLOAD_NAME = re.compile(r"(hrrr|gfs|mrms)_[a-z]+_\d{8}_|(asos|wpc|balloons)_\d{8}_|goes_[a-z]+_\d{8}_")
# product, source, valid time, forecast length, region
Map = tuple[str, str, datetime, int, str]


def past_pairs(until: datetime) -> list[tuple[datetime, int]]:
    """List valid times and forecast lengths for the day before *until*.

    Lengths that only GFS has are for every 6 hours, as its runs are.
    """
    hour = until.hour // PAST_STEP * PAST_STEP
    last = until.replace(hour=hour, minute=0, second=0, microsecond=0)
    times = [last - timedelta(hours=hours) for hours in range(24, -1, -PAST_STEP)]
    return [
        (valid, fxx)
        for valid in times
        for fxx in PAST_LENGTHS
        if fxx <= HRRR_HOURS or valid.hour % 6 == 0
    ]


def ahead_pairs(run: datetime, now: datetime) -> list[tuple[datetime, int]]:
    """List valid times and forecast lengths for the rest of a run.

    After HRRR ends, only 6 AM, noon and 6 PM Mountain are left. Totals start with the run, so
    they still have every hour.
    """
    end = run + timedelta(hours=AHEAD_HOURS)
    pairs = [(valid, (valid - run) // timedelta(hours=1)) for valid in clock.map_times(now, end)]
    return [
        (valid, fxx)
        for valid, fxx in pairs
        if fxx <= HRRR_HOURS or valid.astimezone(clock.MOUNTAIN).hour % 6 == 0
    ]


def maps_for(pairs: Iterable[tuple[datetime, int]], observed: bool) -> list[Map]:
    """List the maps for some valid times and forecast lengths.

    Where no run has exactly that length, the next longer forecast is used. A total is still
    named by the hours it covers, and a type by the length of its forecast.
    """
    from wx_models.plot import REGIONS

    found = []
    for valid, fxx in pairs:
        leads = {name: models.lead(name, valid, fxx) for name in models.MODELS}
        for region in REGIONS:
            # To leave room in the viewer, the West lacks past maps where only GFS goes.
            if region == "west" and observed and fxx > HRRR_HOURS:
                continue
            for source, length in leads.items():
                if length:
                    found.append(("ptype", source, valid, length, region))
                    found.append(("accum", source, valid, fxx, region))
            if observed:
                found.append(("accum", "mrms", valid, fxx, region))
    return list(dict.fromkeys(found))  # several lengths can share a map of types


def _try(job: Callable[[], object]) -> bool:
    try:
        job()
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Skipped: {error}", file=sys.stderr)
        return False
    return True


def _finished(output: Path, item: Map, observed: bool) -> bool:
    """Whether a map was already made, with everything that is drawn on it.

    With *observed*, that includes fronts and stations, which forecast maps do not have.
    """
    from wx_models.plot import map_path

    path = map_path(output, *item)
    overlays = ["pressure", "freezing"] if item[0] == "ptype" else ["clouds"]
    if observed:
        overlays += ["fronts", "dry"] if item[0] == "ptype" else ["fronts"]
    paths = [path, *(path.with_name(f"{path.stem}_{name}.png") for name in overlays)]
    return all(path.exists() for path in paths)


def _plot(item: Map, data: Path, output: Path) -> None:
    from wx_models.plot import plot_accum, plot_ptype

    product, *rest, region = item
    {"ptype": plot_ptype, "accum": plot_accum}[product](*rest, data, output, region)


def _newest_run(now: datetime) -> datetime | None:
    """Return the newest run that both models have finished, or None if there is none."""
    try:
        # The older of the two, so that both models' totals start together.
        return min(
            models.latest_run("hrrr", HRRR_HOURS, now), models.latest_run("gfs", AHEAD_HOURS, now)
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Skipped: no new forecast maps. {error}", file=sys.stderr)
        return None


def _shown_run(output: Path) -> datetime | None:
    """Return the run that the forecast maps in *output* are from, if any."""
    path = output / "forecast.json"
    if not path.exists():
        return None
    run = datetime.strptime(json.loads(path.read_text())["run"], "%Y%m%d_%H")
    return run.replace(tzinfo=timezone.utc)


def refresh(data: Path, output: Path, airport: str, now: datetime | None = None) -> bool:
    """Download and plot what is missing, and remove maps that are out of date."""
    now = now or datetime.now(timezone.utc)
    until = now - timedelta(hours=1, minutes=15)
    newest = _newest_run(now)
    run = newest or _shown_run(output)  # without a new run, the maps of the last one are kept
    pairs = past_pairs(until)
    past = maps_for(pairs, observed=True)
    ahead = maps_for(ahead_pairs(run, now), observed=False) if run else []
    todo = [item for item in past if not _finished(output, item, observed=True)]
    past_times = sorted({valid for _, _, valid, _, _ in todo})
    if newest:
        todo += [item for item in ahead if not _finished(output, item, observed=False)]

    jobs = {}
    for product, source, valid, fxx, _ in todo:
        key = source, valid, fxx
        if source == "mrms":
            jobs[("accum", *key)] = partial(mrms.download_accum, valid, fxx, data)
        elif product == "accum":
            jobs[("accum", *key)] = partial(models.download_accum, *key, data)
            clouds = source, valid, models.lead(*key)
            jobs[("clouds", *clouds)] = partial(models.download_clouds, *clouds, data)
        else:
            jobs[("ptype", *key)] = partial(models.download_ptype, *key, data)
            jobs[("weather", *key)] = partial(models.download_weather, *key, data)
    with ThreadPoolExecutor(8) as pool:
        done = [newest is not None, *pool.map(_try, jobs.values())]
    for valid in past_times:
        done.append(_try(partial(wpc.download, valid, data)))
        done.append(_try(partial(asos.download, valid, data)))
        done.append(_try(partial(satellite.download, valid, data)))

    with ProcessPoolExecutor(PLOT_WORKERS) as pool:
        futures = [pool.submit(_plot, item, data, output) for item in todo]
        done += [_try(future.result) for future in futures]
    # Every 6 hours, so that both models have a run for every length and no hour counts twice.
    main = [(valid, fxx) for valid, fxx in pairs if valid.hour % 6 == 0]
    done.append(scores.update(main, data, output / scores.FILE))
    done.append(scores.update(pairs, data, output / scores.MAPS_FILE, for_maps=True))
    done.append(refresh_chart(data, output, airport, now))
    done.append(_try(partial(wind.update, airport, now, data, output)))
    times = sorted({valid for valid, _ in pairs})
    done += [_make_profiles(valid, data, output, airport) for valid in times]

    _remove_old(output, [*past, *ahead])
    wanted = {profiles.path_for(output, v, fxx) for v in times for fxx in profiles.LENGTHS}
    for path in set(output.glob("profiles_*.json")) - wanted:
        path.unlink()
    if run:
        content = {"made": int(now.timestamp()), "run": f"{run:%Y%m%d_%H}"}
        save(output / "forecast.json", json.dumps(content).encode())
    return all(done)


def _make_profiles(valid: datetime, data: Path, output: Path, airport: str) -> bool:
    """Make the profiles of one time that are missing or lack a sounding, for each length."""
    _try(partial(balloons.download, valid, data))
    paths = {fxx: profiles.path_for(output, valid, fxx) for fxx in profiles.LENGTHS}
    chart = output / f"series_{airport}.json"

    def make(fxx: int) -> None:
        asos.download(valid, data)
        for model, hours in profiles.leads(valid, fxx).items():
            models.download_ptype(model, valid, hours, data)
        place = json.loads(chart.read_text()).get("place") if chart.exists() else None
        profiles.make(valid, fxx, data, output, airport, place)

    todo = [fxx for fxx, path in paths.items() if not profiles.finished(path, valid, data)]
    done = [_try(partial(make, fxx)) for fxx in todo]
    # A lookup that failed is tried again at the next refresh.
    done += [_try(partial(profiles.add_names, path)) for path in paths.values() if path.exists()]
    return all(done)


def refresh_chart(data: Path, output: Path, airport: str, now: datetime | None = None) -> bool:
    """Update the airport's reports and forecasts. If that fails, the old ones are kept."""
    now = now or datetime.now(timezone.utc)
    return _try(
        lambda: station.save_series(airport, station.latest_runs(now), now, data, output)
    )


def remove_downloads(data: Path, days: int, now: datetime | None = None) -> int:
    """Delete this package's downloads that were saved more than *days* ago, and count them."""
    now = now or datetime.now(timezone.utc)
    old = [
        path
        for path in data.glob("*")
        if DOWNLOAD_NAME.match(path.name)
        and path.stat().st_mtime < (now - timedelta(days=days)).timestamp()
    ]
    for path in old:
        path.unlink()
    return len(old)


def _remove_old(output: Path, wanted: list[Map]) -> None:
    from wx_models.plot import map_path

    names = {map_path(output, *item).name for item in wanted}
    for path in output.glob("*.png"):
        if PLOT_NAME.fullmatch(path.name) and path.name not in names:
            overlays = [path.with_name(f"{path.stem}_{name}.png") for name in OVERLAYS]
            for old in [path, path.with_suffix(".csv"), *overlays]:
                old.unlink(missing_ok=True)
