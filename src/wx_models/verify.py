"""Compare forecast precipitation types with station reports."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.spatial import KDTree

from wx_models.categories import CATEGORIES, OTHER, dominant

EARTH_RADIUS_KM = 6371.0


def _unit_vectors(lats, lons) -> np.ndarray:
    lat, lon = np.radians(np.ravel(lats)), np.radians(np.ravel(lons))
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


class GridMatcher:
    """Find the nearest grid point by true distance, not by degrees."""

    def __init__(self, lats: np.ndarray, lons: np.ndarray, max_km: float = 5):
        self._max_km = max_km
        self._tree = KDTree(_unit_vectors(lats, lons))

    def nearest(self, lats, lons) -> tuple[np.ndarray, np.ndarray]:
        """Return flat grid indices, and whether each one is close enough."""
        distance, index = self._query(lats, lons)
        return index, distance <= self._max_km

    def distance(self, lats, lons) -> np.ndarray:
        """Return how many km away the nearest grid point is."""
        return self._query(lats, lons)[0]

    def _query(self, lats, lons) -> tuple[np.ndarray, np.ndarray]:
        chord, index = self._tree.query(_unit_vectors(lats, lons))
        return 2 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord / 2, 0, 1)), index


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


def _at_stations(
    flags: Mapping[str, np.ndarray], matcher: GridMatcher, stations: pd.DataFrame
) -> tuple[dict, dict]:
    """Return the observed and forecast flags at each station.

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
    return observed, forecast


def verify_grid(
    flags: Mapping[str, np.ndarray], matcher: GridMatcher, stations: pd.DataFrame
) -> pd.DataFrame:
    """Score gridded type flags at the stations."""
    return score_types(*_at_stations(flags, matcher, stations))


def count_types(
    flags: Mapping[str, np.ndarray], matcher: GridMatcher, stations: pd.DataFrame
) -> np.ndarray:
    """Count the stations by what they reported (rows) and what was forecast (columns).

    Both are numbered as by ``dominant``: none, then CATEGORIES.
    """
    observed, forecast = _at_stations(flags, matcher, stations)
    counts = np.zeros((len(CATEGORIES) + 1,) * 2, dtype=int)
    np.add.at(counts, (dominant(observed), dominant(forecast)), 1)
    return counts
