"""Download, plot and view precipitation from HRRR, GFS, MRMS and ASOS, with WPC fronts."""

from __future__ import annotations

import argparse
import sys
import webbrowser
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path

from wx_models import asos, models, mrms, satellite, wpc

PRODUCTS = ("ptype", "accum")
MAX_WORKERS = 4


def parse_time(text: str) -> datetime:
    try:
        return datetime.strptime(text, "%Y-%m-%dT%H").replace(tzinfo=timezone.utc)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not in the form YYYY-MM-DDTHH") from None


def parse_count(text: str) -> int:
    if not text.isdecimal() or int(text) == 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number above 0")
    return int(text)


def observed_until() -> datetime:
    """Return the latest time that an MRMS analysis should be available for."""
    return datetime.now(timezone.utc) - timedelta(hours=1, minutes=15)


def latest_valid(ready: datetime) -> datetime:
    """Return the last 00, 06, 12 or 18 UTC before *ready*.

    Both models have forecasts of 6, 12, 18 hours and so on for those times.
    """
    return ready.replace(hour=ready.hour // 6 * 6, minute=0, second=0, microsecond=0)


def targets(args: argparse.Namespace) -> list[tuple[datetime, int]]:
    """List the valid time and forecast length pairs that were asked for."""
    if args.run:
        return [(run + timedelta(hours=fxx), fxx) for run in args.run for fxx in args.fxx]
    valid_times = args.valid or [latest_valid(observed_until())]
    return [(valid, fxx) for valid in valid_times for fxx in args.fxx]


def forecasts(args: argparse.Namespace, product: str) -> list[tuple[str, datetime, int]]:
    """List the model forecasts that exist for those pairs."""
    result = []
    if product not in args.product:
        return result
    for valid, fxx in targets(args):
        for model in args.model:
            # A total can also come from the end of a longer forecast.
            length = models.lead(model, valid, fxx) if product == "accum" else fxx
            if length and models.MODELS[model].has(valid, length):
                result.append((model, valid, fxx))
            else:
                name = models.MODELS[model].name
                print(f"No {name} {fxx}-hour {product} forecast for {valid:%Y-%m-%d %H} UTC")
    return result


def observed(args: argparse.Namespace) -> list[tuple[datetime, int]]:
    """List the pairs that are far enough in the past to have observations."""
    return [(valid, fxx) for valid, fxx in targets(args) if valid <= observed_until()]


def attempt(job: Callable[[], object]) -> bool:
    """Run one job. If it fails, say why and let the others carry on."""
    try:
        result = job()
    except (OSError, RuntimeError, ValueError) as error:  # OSError includes requests' errors
        print(f"Skipped: {error}", file=sys.stderr)
        return False
    print(*(result if isinstance(result, list) else [result]), sep="\n")
    return True


def download(args: argparse.Namespace) -> bool:
    jobs = []
    for forecast in forecasts(args, "accum"):
        model, valid, _ = forecast
        jobs.append(partial(models.download_accum, *forecast, args.data))
        jobs.append(
            partial(models.download_clouds, model, valid, models.lead(*forecast), args.data)
        )
    for forecast in forecasts(args, "ptype"):
        jobs.append(partial(models.download_ptype, *forecast, args.data))
        jobs.append(partial(models.download_weather, *forecast, args.data))
    if "accum" in args.product:
        jobs += [partial(mrms.download_accum, *pair, args.data) for pair in observed(args)]
    failed = [job for job in jobs if not attempt(job)]

    # Maps can do without stations, clouds and fronts, so these do not count as failures.
    past = sorted({valid for valid, _ in observed(args)})
    if "ptype" in args.product:
        for valid in past:
            if not attempt(partial(asos.download, valid, args.data)):
                print("Maps without ASOS reports will not show stations", file=sys.stderr)
                break
    if "accum" in args.product:
        for valid in past:
            if not attempt(partial(satellite.download, valid, args.data)):
                print(f"Maps for {valid:%Y-%m-%d %H} UTC will not show clouds", file=sys.stderr)
    for valid in past:
        if not attempt(partial(wpc.download, valid, args.data)):
            print(f"Maps for {valid:%Y-%m-%d %H} UTC will not show fronts", file=sys.stderr)
    return not failed


def plot(args: argparse.Namespace) -> bool:
    from wx_models.plot import plot_accum, plot_ptype

    jobs = [(plot_ptype, *forecast) for forecast in forecasts(args, "ptype")]
    jobs += [(plot_accum, *forecast) for forecast in forecasts(args, "accum")]
    if "accum" in args.product:
        jobs += [(plot_accum, "mrms", valid, fxx) for valid, fxx in observed(args)]
    with ProcessPoolExecutor(MAX_WORKERS) as pool:
        futures = [pool.submit(*job, args.data, args.output) for job in jobs]
        failed = [future for future in futures if not attempt(future.result)]
    return not failed


def view(args: argparse.Namespace) -> bool:
    from wx_models.view import build_page

    page = build_page(args.output).resolve()
    print(page)
    webbrowser.open(page.as_uri())
    return True


def refresh(args: argparse.Namespace) -> bool:
    from wx_models.refresh import refresh as update
    from wx_models.refresh import refresh_chart, remove_downloads
    from wx_models.view import build_site

    done = (refresh_chart if args.chart else update)(args.data, args.output, args.station)
    print(build_site(args.output, args.site).resolve())
    if args.keep_days is not None:
        print(f"Deleted {remove_downloads(args.data, args.keep_days)} old downloads")
    return done


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wx-models", description=__doc__)
    commands = parser.add_subparsers(required=True)

    times = argparse.ArgumentParser(add_help=False)
    start = times.add_mutually_exclusive_group()
    start.add_argument("--valid", type=parse_time, nargs="+", metavar="YYYY-MM-DDTHH",
                       help="valid times in UTC (default: the latest 00, 06, 12 or 18 UTC)")
    start.add_argument("--run", type=parse_time, nargs="+", metavar="YYYY-MM-DDTHH",
                       help="model start times in UTC, instead of valid times")
    times.add_argument("--fxx", type=parse_count, nargs="+", default=[6, 12, 24, 48], metavar="HOURS",
                       help="forecast lengths, also the accumulation period (default: 6 12 24 48)")
    times.add_argument("--model", nargs="+", default=list(models.MODELS), choices=models.MODELS,
                       help="default: all")
    times.add_argument("--product", nargs="+", default=PRODUCTS, choices=PRODUCTS,
                       help="default: both")
    times.add_argument("--data", type=Path, default=Path("data"))
    output = argparse.ArgumentParser(add_help=False)
    output.add_argument("--output", type=Path, default=Path("output"))

    commands.add_parser("download", parents=[times], help="save the data").set_defaults(
        command=download)
    commands.add_parser("plot", parents=[times, output], help="make maps").set_defaults(
        command=plot)
    commands.add_parser("view", parents=[output], help="browse the maps").set_defaults(
        command=view)
    keep = commands.add_parser(
        "refresh",
        parents=[output],
        help="map the last day and the days ahead, chart an airport, and build a web page",
    )
    keep.add_argument("--data", type=Path, default=Path("data"))
    keep.add_argument("--site", type=Path, default=Path("site"))
    keep.add_argument("--station", default="KLMO", help="airport to chart (default: KLMO)")
    keep.add_argument("--chart", action="store_true", help="only update the airport's chart")
    keep.add_argument("--keep-days", type=parse_count, metavar="DAYS",
                      help="delete downloads saved longer ago than this (default: keep them all)")
    keep.set_defaults(command=refresh)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Return 0, or 1 if any download or plot failed."""
    args = build_parser().parse_args(argv)
    return 0 if args.command(args) else 1
