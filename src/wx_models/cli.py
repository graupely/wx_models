"""Download, plot and view precipitation of the storm of January 25-26, 2026."""

from __future__ import annotations

import argparse
import sys
import webbrowser
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path

from wx_models import amounts, asos, models, mrms, reports, satellite
from wx_models.categories import CATEGORIES

PRODUCTS = ("ptype", "accum", "amounts")
DOWNLOAD_WORKERS = 8
PLOT_WORKERS = 4
# The two days in every time zone of the lower 48 states, in UTC.
START = datetime(2026, 1, 25, tzinfo=timezone.utc)
CASE = [START + timedelta(hours=hours) for hours in range(0, 55, 3)]
LENGTHS = (6, 12, 24, 48)
# product, source, valid time, forecast length (0 for the types that stations reported)
Map = tuple[str, str, datetime, int]


def parse_time(text: str) -> datetime:
    try:
        return datetime.strptime(text, "%Y-%m-%dT%H").replace(tzinfo=timezone.utc)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not in the form YYYY-MM-DDTHH") from None


def parse_count(text: str) -> int:
    if not text.isdecimal() or int(text) == 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number above 0")
    return int(text)


def maps(args: argparse.Namespace) -> list[Map]:
    """List the maps to make.

    Where no run has exactly the wanted length, the next longer forecast is used. A total is
    still named by the hours it covers, and a type by the length of its forecast. Times that a
    model has no forecast of that length for are left out.
    """
    found = []
    for valid in args.valid:
        for fxx in args.fxx:
            leads = {name: models.lead(name, valid, fxx) for name in models.MODELS}
            if not all(leads.values()):
                continue
            found += [("ptype", name, valid, length) for name, length in leads.items()]
            found += [("accum", source, valid, fxx) for source in ("mrms", *leads)]
        found.append(("ptype", "asos", valid, 0))
    # Several lengths can share a map of types.
    return [item for item in dict.fromkeys(found) if item[0] in args.product]


def amount_windows(args: argparse.Namespace) -> list[tuple[datetime, int]]:
    """List the valid times and lengths of the maps of each type's amount.

    They are for every 6 hours, when HRRR has a forecast of every length.
    """
    if "amounts" not in args.product:
        return []
    return [
        (valid, fxx)
        for valid in args.valid
        for fxx in args.fxx
        if valid.hour % 6 == 0 and models.MODELS["hrrr"].has(valid, fxx)
    ]


def runs(windows: Iterable[tuple[datetime, int]]) -> dict[datetime, list[int]]:
    """Return the lengths that are needed of each run."""
    found = {}
    for valid, fxx in windows:
        found.setdefault(valid - timedelta(hours=fxx), set()).add(fxx)
    return {run: sorted(lengths) for run, lengths in sorted(found.items())}


def observed_hours(windows: Iterable[tuple[datetime, int]]) -> list[datetime]:
    return sorted({valid - timedelta(hours=back) for valid, fxx in windows for back in range(fxx)})


def attempt(job: Callable[[], object]) -> bool:
    """Run one job. If it fails, say why and let the others carry on."""
    try:
        result = job()
    except (OSError, RuntimeError, ValueError) as error:  # OSError includes requests' errors
        print(f"Skipped: {error}", file=sys.stderr)
        return False
    print(*(result if isinstance(result, list) else [result]), sep="\n")
    return True


def downloads(wanted: Iterable[Map], data: Path) -> list[Callable[[], object]]:
    """List the downloads that some maps need, each once."""
    jobs = {}
    for product, source, valid, fxx in wanted:
        if source == "asos":
            continue  # download() gets these, one at a time
        if product == "ptype":
            for get in (models.download_ptype, models.download_weather):
                jobs[get, source, valid, fxx] = partial(get, source, valid, fxx, data)
        elif source == "mrms":
            jobs["accum", valid, fxx] = partial(mrms.download_accum, valid, fxx, data)
            jobs["clouds", valid] = partial(satellite.download, valid, data)
        else:
            length = models.lead(source, valid, fxx)
            jobs["accum", source, valid, fxx] = partial(
                models.download_accum, source, valid, fxx, data
            )
            jobs["clouds", source, valid, length] = partial(
                models.download_clouds, source, valid, length, data
            )
    return list(jobs.values())


def download(args: argparse.Namespace) -> bool:
    wanted, windows = maps(args), amount_windows(args)
    jobs = downloads(wanted, args.data)
    for run, lengths in runs(windows).items():
        for fxx in range(1, max(lengths) + 1):
            jobs.append(partial(amounts.download_hour, run, fxx, args.data))
    for valid, fxx in windows:  # their grid is that of the amounts
        jobs.append(partial(models.download_accum, "hrrr", valid, fxx, args.data))
    hours = observed_hours(windows)
    jobs += [partial(mrms.download_accum, end, 1, args.data) for end in hours]
    with ThreadPoolExecutor(DOWNLOAD_WORKERS) as pool:
        done = list(pool.map(attempt, jobs))
    if hours:
        start = hours[0] - timedelta(hours=1)
        done.append(attempt(partial(reports.download, start, hours[-1], args.data)))
    # One at a time, as each asks for about 2,000 files at once.
    for valid in sorted({valid for product, _, valid, _ in wanted if product == "ptype"}):
        done.append(attempt(partial(asos.download, valid, args.data)))
    return all(done)


def _amount_jobs(args: argparse.Namespace, pool: ProcessPoolExecutor) -> list[bool]:
    """Work out the amounts of each type, compare them with what was observed, and map them."""
    from wx_models import compare
    from wx_models.plot import plot_amount

    windows = amount_windows(args)
    if not windows:
        return []
    hourly = reports.hourly(args.data)
    by_hour = dict(tuple(hourly.groupby("end")))
    jobs = [pool.submit(amounts.add_up, *run, args.data) for run in runs(windows).items()]
    jobs += [
        pool.submit(reports.estimate_hour, end, by_hour[end], args.data)
        for end in observed_hours(windows)
    ]
    done = [attempt(job.result) for job in jobs]
    if not all(done):
        return [False]
    hourly["mrms"] = reports.mrms_at(hourly, args.data)
    compared = [
        pool.submit(compare.compare_run, *run, hourly, args.data)
        for run in runs(windows).items()
    ]
    compare.save_all([job.result() for job in compared], args.output)
    jobs = [
        pool.submit(plot_amount, category, source, *window, args.data, args.output)
        for window in windows
        for category in CATEGORIES
        for source in ("observed", "hrrr", "flags")
    ]
    return [attempt(job.result) for job in jobs]


def plot(args: argparse.Namespace) -> bool:
    from wx_models.plot import download_borders, plot_accum, plot_ptype, plot_stations

    download_borders()
    def job(product: str, source: str, valid: datetime, fxx: int) -> tuple:
        if source == "asos":
            return plot_stations, valid
        return {"ptype": plot_ptype, "accum": plot_accum}[product], source, valid, fxx

    with ProcessPoolExecutor(PLOT_WORKERS) as pool:
        futures = [
            pool.submit(*job(*item), args.data, args.output) for item in maps(args)
        ]
        done = [attempt(future.result) for future in futures] + _amount_jobs(args, pool)
    return all(done)


def view(args: argparse.Namespace) -> bool:
    from wx_models.view import build_page

    page = build_page(args.output).resolve()
    print(page)
    webbrowser.open(page.as_uri())
    return True


def site(args: argparse.Namespace) -> bool:
    from wx_models.view import build_site

    print(build_site(args.output, args.site).resolve())
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wx-models", description=__doc__)
    commands = parser.add_subparsers(required=True)

    times = argparse.ArgumentParser(add_help=False)
    times.add_argument("--valid", type=parse_time, nargs="+", default=CASE,
                       metavar="YYYY-MM-DDTHH",
                       help="valid times in UTC (default: every 3 hours of the storm)")
    times.add_argument("--fxx", type=parse_count, nargs="+", default=LENGTHS, metavar="HOURS",
                       help="forecast lengths, also the accumulation period (default: 6 12 24 48)")
    times.add_argument("--product", nargs="+", default=PRODUCTS, choices=PRODUCTS,
                       help="default: all")
    times.add_argument("--data", type=Path, default=Path("data"))
    output = argparse.ArgumentParser(add_help=False)
    output.add_argument("--output", type=Path, default=Path("output"))

    commands.add_parser("download", parents=[times], help="save the data").set_defaults(
        command=download)
    commands.add_parser("plot", parents=[times, output], help="make maps").set_defaults(
        command=plot)
    commands.add_parser("view", parents=[output], help="browse the maps").set_defaults(
        command=view)
    pack = commands.add_parser("site", parents=[output], help="build the page for the web")
    pack.add_argument("--site", type=Path, default=Path("site"))
    pack.set_defaults(command=site)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Return 0, or 1 if any download or plot failed."""
    args = build_parser().parse_args(argv)
    return 0 if args.command(args) else 1
