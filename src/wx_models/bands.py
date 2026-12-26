"""Split the West by terrain height and by distance from the coast."""

from __future__ import annotations

from functools import cache

import numpy as np

from wx_models.verify import GridMatcher

# Where one band ends and the next starts.
EDGES = {"height": (1000, 3000, 5000, 7000), "coast": (50, 150, 300, 600)}  # feet, miles
NAMES = [f"west_{kind}_{i}" for kind, edges in EDGES.items() for i in range(len(edges) + 1)]
FEET_PER_METER = 3.28084
KM_PER_MILE = 1.609344
PACIFIC = (-130, 30, -117, 50)  # west, south, east, north. Leaves out the Gulf of California.


@cache
def _coast() -> GridMatcher:
    """Return points a few miles apart along the coast, which includes Puget Sound."""
    import shapely
    from cartopy.io import shapereader

    path = shapereader.natural_earth("50m", "physical", "coastline")
    lines = np.array(list(shapereader.Reader(path).geometries()), dtype=object)
    lons, lats = shapely.get_coordinates(shapely.segmentize(lines, 0.05)).T
    west, south, east, north = PACIFIC
    near = (lons > west) & (lons < east) & (lats > south) & (lats < north)
    return GridMatcher(lats[near], lons[near])


def miles_from_coast(lats, lons) -> np.ndarray:
    return _coast().distance(lats, lons) / KM_PER_MILE


def split(lats, lons, meters, inside) -> dict[str, np.ndarray]:
    """Return which of the places that are *inside* are in each band.

    *meters* is the height of their ground.
    """
    shape = np.shape(lats)
    values = {
        "height": np.asarray(meters) * FEET_PER_METER,
        "coast": miles_from_coast(lats, lons).reshape(shape),
    }
    return {
        f"west_{kind}_{i}": np.asarray(inside) & (np.digitize(values[kind], edges) == i)
        for kind, edges in EDGES.items()
        for i in range(len(edges) + 1)
    }
