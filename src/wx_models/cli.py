"""Download, plot and view precipitation from HRRR, MRMS and ASOS."""

from __future__ import annotations

import argparse
import webbrowser
from datetime import datetime, timedelta, timezone
from pathlib import Path

PRODUCTS = ("ptype", "accum")
FORECAST_HOURS = (1, 3, 6, 12, 24, 48)


def parse_time(text: str) -> datetime:
    try:
        return datetime.strptime(text, "%Y-%m-%dT%H").replace(tzinfo=timezone.utc)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not in the form YYYY-MM-DDTHH") from None


def download(args: argparse.Namespace) -> None:
    from wx_models import asos, hrrr, mrms

    for valid in args.valid:
        if "accum" in args.product:
            for fxx in args.fxx:
                print(mrms.download_accum(valid, fxx, args.data))
                print(hrrr.download_accum(valid, fxx, args.data))
        if "ptype" in args.product:
            for fxx in args.fxx:
                print(hrrr.download_ptype(valid, fxx, args.data))
            print(asos.download(valid, args.data))


def plot(args: argparse.Namespace) -> None:
    from wx_models.plot import plot_accum, plot_ptype

    makers = {"ptype": plot_ptype, "accum": plot_accum}
    for valid in args.valid:
        for fxx in args.fxx:
            for product in args.product:
                for path in makers[product](valid, fxx, args.data, args.output):
                    print(path)


def view(args: argparse.Namespace) -> None:
    from wx_models.view import build_page

    page = build_page(args.output).resolve()
    print(page)
    webbrowser.open(page.as_uri())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wx-models", description=__doc__)
    commands = parser.add_subparsers(required=True)

    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    times = argparse.ArgumentParser(add_help=False)
    times.add_argument("--valid", type=parse_time, nargs="+", default=[now - timedelta(hours=1)],
                       metavar="YYYY-MM-DDTHH", help="valid times in UTC (default: latest)")
    times.add_argument("--fxx", type=int, nargs="+", default=[1, 6], choices=FORECAST_HOURS,
                       help="forecast hours, also the accumulation period (default: 1 6)")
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
