"""Split the lower 48 states into NOAA's nine climate regions."""

from __future__ import annotations

from functools import cache

import numpy as np

# https://www.ncei.noaa.gov/access/monitoring/reference-maps/us-climate-regions
# The region of California and Nevada is NOAA's "West", which is a larger area on the page.
AREAS = {
    "northwest": ("Northwest", "ID OR WA"),
    "california_nevada": ("California and Nevada", "CA NV"),
    "southwest": ("Southwest", "AZ CO NM UT"),
    "northern_plains": ("Northern Rockies and Plains", "MT NE ND SD WY"),
    "south": ("South", "AR KS LA MS OK TX"),
    "upper_midwest": ("Upper Midwest", "IA MI MN WI"),
    "ohio_valley": ("Ohio Valley", "IL IN KY MO OH TN WV"),
    "southeast": ("Southeast", "AL FL GA NC SC VA"),
    "northeast": ("Northeast", "CT DC DE MA MD ME NH NJ NY PA RI VT"),
}
# How they are saved with the scores.
NAMES = [f"area_{key}" for key in AREAS]
WIDTH = 600  # of the drawn map, in its own units


@cache
def states() -> dict[str, object]:
    """Return the outline of each state, and of the District of Columbia."""
    from cartopy.io import shapereader

    path = shapereader.natural_earth("50m", "cultural", "admin_1_states_provinces_lakes")
    return {
        record.attributes["postal"]: record.geometry
        for record in shapereader.Reader(path).records()
        if record.attributes["iso_a2"] == "US"
    }


@cache
def _shapes() -> list:
    import shapely

    return [shapely.union_all([states()[s] for s in some.split()]) for _, some in AREAS.values()]


def split_boxes(lats: np.ndarray, lons: np.ndarray) -> dict[str, np.ndarray]:
    """Return which places are in each region. Those outside of the 48 states are in none."""
    import shapely

    return {
        name: shapely.contains_xy(shape, lons, lats)
        for name, shape in zip(NAMES, _shapes(), strict=True)
    }


def split_stations(lats, lons) -> dict[str, np.ndarray]:
    """Return which stations are in each region. One off the drawn coast is in the nearest."""
    import shapely

    index = shapely.STRtree(_shapes()).nearest(shapely.points(lons, lats))
    return {name: index == i for i, name in enumerate(NAMES)}


@cache
def outlines() -> dict:
    """Return a small map of the regions as SVG paths, and where to write on each."""
    import shapely

    from wx_models.plot import PLATE, REGIONS

    def project(points):
        return REGIONS["us"].projection.transform_points(PLATE, *points.T)[:, :2]

    order = [(name, s) for name, (_, some) in zip(NAMES, AREAS.values()) for s in some.split()]
    shapes = shapely.transform([shapely.segmentize(states()[s], 0.5) for _, s in order], project)
    west, south, east, north = shapely.total_bounds(shapes)
    scale = WIDTH / (east - west)
    shapes = shapely.transform(
        shapes, lambda points: (points - (west, north)) * (scale, -scale)
    )
    # Neighbors keep the same border, so there are no gaps between them.
    shapes = shapely.coverage_simplify(shapes, 1.5)

    def path(shape) -> str:
        parts = [part for part in shapely.get_parts(shape) if part.area > 3]
        rings = [np.round(shapely.get_coordinates(part.exterior)[:-1], 1) for part in parts]
        return "".join(f"M{' '.join(f'{x:g},{y:g}' for x, y in ring)}Z" for ring in rings)

    found = []
    for name, (label, _) in zip(NAMES, AREAS.values(), strict=True):
        own = [shape for (area, _), shape in zip(order, shapes, strict=True) if area == name]
        whole = shapely.union_all(own)
        x, y = max(shapely.get_parts(whole), key=lambda part: part.area).centroid.coords[0]
        found.append(
            {
                "name": name,
                "label": label,
                "at": [round(x), round(y)],
                "edge": path(whole),
                "states": "".join(map(path, own)),
            }
        )
    return {"width": WIDTH, "height": int(np.ceil((north - south) * scale)), "areas": found}
