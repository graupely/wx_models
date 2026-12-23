"""Download, plot and view precipitation from HRRR, GFS, MRMS and ASOS."""

from __future__ import annotations

import argparse
import sys
import webbrowser
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from wx_models import asos, models, mrms

PRODUCTS = ("ptype", "accum")
MAX_WORKERS = 4


def parse_time(text: str) -> datetime:
    try:
        return datetime.strptime(text, "%Y-%m-%dT%H").replace(tzinfo=timezone.utc)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not in the form YYYY-MM-DDTHH") from None


def latest_valid(now: datetime) -> datetime:
    """Return the last 00, 06, 12 or 18 UTC with an MRMS analysis available.

    Both models have forecasts of 6, 12, 18 hours and so on for those times.
    """
    ready = now - timedelta(hours=1, minutes=15)
    return ready.replace(hour=ready.hour // 6 * 6, minute=0, second=0, microsecond=0)


def forecasts(args: argparse.Namespace) -> list[tuple[str, datetime, int]]:
    """List the model, valid time and forecast hour combinations that exist."""
    result = []
    for valid in args.valid:
        for fxx in args.fxx:
            for model in args.model:
                if models.MODELS[model].has(valid, fxx):
                    result.append((model, valid, fxx))
                else:
                    name = models.MODELS[model].name
                    print(f"No {name} {fxx}-hour forecast for {valid:%Y-%m-%d %H} UTC")
    return result


def download(args: argparse.Namespace) -> None:
    for model, valid, fxx in forecasts(args):
        if "accum" in args.product:
            print(models.download_accum(model, valid, fxx, args.data))
        if "ptype" in args.product:
            print(models.download_ptype(model, valid, fxx, args.data))
    for valid in args.valid:
        if "accum" in args.product:
            for fxx in args.fxx:
                print(*mrms.download_accum(valid, fxx, args.data), sep="\n")
        if "ptype" in args.product:
            try:
                print(asos.download(valid, args.data))
            except requests.RequestException as error:
                print(f"No ASOS reports, so maps will not show stations: {error}", file=sys.stderr)


def plot(args: argparse.Namespace) -> None:
    from wx_models.plot import plot_accum, plot_ptype

    jobs = []
    for forecast in forecasts(args):
        jobs += [(plot_ptype, *forecast)] if "ptype" in args.product else []
        jobs += [(plot_accum, *forecast)] if "accum" in args.product else []
    if "accum" in args.product:
        jobs += [(plot_accum, "mrms", valid, fxx) for valid in args.valid for fxx in args.fxx]
    with ProcessPoolExecutor(MAX_WORKERS) as pool:
        for result in [pool.submit(*job, args.data, args.output) for job in jobs]:
            print(result.result())


def view(args: argparse.Namespace) -> None:
    from wx_models.view import build_page

    page = build_page(args.output).resolve()
    print(page)
    webbrowser.open(page.as_uri())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wx-models", description=__doc__)
    commands = parser.add_subparsers(required=True)

    times = argparse.ArgumentParser(add_help=False)
    times.add_argument("--valid", type=parse_time, nargs="+", metavar="YYYY-MM-DDTHH",
                       default=[latest_valid(datetime.now(timezone.utc))],
                       help="valid times in UTC (default: the latest 00, 06, 12 or 18 UTC)")
    times.add_argument("--fxx", type=int, nargs="+", default=[6, 12, 24, 48], metavar="HOURS",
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
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.command(args)
