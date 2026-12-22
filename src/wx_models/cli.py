"""Command line: verify HRRR precipitation type against ASOS for one valid time."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from wx_models.io import asos, hrrr
from wx_models.verify.match import GridMatcher
from wx_models.verify.scores import verify_grid


def parse_time(text: str) -> datetime:
    try:
        return datetime.strptime(text, "%Y-%m-%dT%H").replace(tzinfo=timezone.utc)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not in the form YYYY-MM-DDTHH") from None


def run(valid: datetime, forecast_hours: list[int], output: Path, cache: Path) -> pd.DataFrame:
    """Write one map per forecast hour and one CSV of scores, and return the scores."""
    from wx_models.plot.maps import plot_ptype

    reports = asos.fetch(valid - asos.WINDOW, valid + asos.WINDOW)
    stations = asos.nearest_reports(reports, valid)
    output.mkdir(parents=True, exist_ok=True)

    tables = []
    matcher = None
    for fxx in forecast_hours:
        start = valid - timedelta(hours=fxx)
        grid = hrrr.load_ptype(start, fxx, cache)
        if matcher is None:
            matcher = GridMatcher(grid.lats, grid.lons)
        scores = verify_grid(grid.flags, matcher, stations)
        plot_ptype(
            grid,
            stations,
            scores,
            f"HRRR F{fxx:02d} and ASOS precipitation type\n"
            f"Run {start:%Y-%m-%d %H} UTC, valid {valid:%Y-%m-%d %H} UTC",
            output / f"ptype_{valid:%Y%m%d_%H}z_f{fxx:02d}.png",
        )
        scores.insert(0, "fxx", fxx)
        scores.insert(0, "valid", valid.isoformat())
        tables.append(scores)

    result = pd.concat(tables, ignore_index=True)
    result.to_csv(output / f"ptype_scores_{valid:%Y%m%d_%H}z.csv", index=False)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="wx-models", description=__doc__)
    parser.add_argument("--valid", type=parse_time, metavar="YYYY-MM-DDTHH",
                        help="valid time in UTC (default: the last full hour, minus one hour)")
    parser.add_argument("--fxx", type=int, nargs="+", default=[1, 3, 6, 12],
                        help="forecast hours (default: 1 3 6 12)")
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    args = parser.parse_args(argv)

    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    valid = args.valid or now - timedelta(hours=1)
    print(run(valid, args.fxx, args.output, args.cache).to_string(index=False))
