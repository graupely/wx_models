"""Match stations to model grid points."""

from __future__ import annotations

import numpy as np
from scipy.spatial import KDTree

EARTH_RADIUS_KM = 6371.0


def _unit_vectors(lats, lons) -> np.ndarray:
    lat, lon = np.radians(np.ravel(lats)), np.radians(np.ravel(lons))
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


class GridMatcher:
    """Find the nearest grid point by true distance, not by degrees."""

    def __init__(self, lats: np.ndarray, lons: np.ndarray):
        self._tree = KDTree(_unit_vectors(lats, lons))

    def nearest(self, lats, lons, max_km: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
        """Return flat grid indices, and whether each one is within *max_km*."""
        chord, index = self._tree.query(_unit_vectors(lats, lons))
        distance = 2 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord / 2, 0, 1))
        return index, distance <= max_km
