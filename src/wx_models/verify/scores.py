"""Score forecast precipitation types against station reports."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from wx_models.ptype.categories import CATEGORIES, OTHER
from wx_models.verify.match import GridMatcher


def score_types(observed: Mapping, forecast: Mapping) -> pd.DataFrame:
    """Return hits, misses, false alarms, POD and FAR for each category.

    Both inputs map each category to a boolean array over stations. Categories
    are scored independently, so a rain and snow mix counts towards both.
    """
    rows = []
    for category in CATEGORIES:
        obs, fcst = np.asarray(observed[category]), np.asarray(forecast[category])
        tp, fn, fp = int((obs & fcst).sum()), int((obs & ~fcst).sum()), int((~obs & fcst).sum())
        rows.append(
            {
                "category": category,
                "tp": tp,
                "fn": fn,
                "fp": fp,
                "pod": tp / (tp + fn) if tp + fn else np.nan,
                "far": fp / (tp + fp) if tp + fp else np.nan,
            }
        )
    return pd.DataFrame(rows)


def verify_grid(
    flags: Mapping[str, np.ndarray], matcher: GridMatcher, stations: pd.DataFrame
) -> pd.DataFrame:
    """Score gridded type flags at the stations.

    Stations off the grid are dropped, as are reports holding a type that
    cannot be categorised, such as unknown precipitation or hail.
    """
    index, on_grid = matcher.nearest(stations["lat"], stations["lon"])
    usable = on_grid & np.array([OTHER not in types for types in stations["types"]], dtype=bool)
    observed = {
        category: np.array([category in types for types in stations["types"]], dtype=bool)[usable]
        for category in CATEGORIES
    }
    forecast = {category: flags[category].ravel()[index[usable]] for category in CATEGORIES}
    return score_types(observed, forecast)
