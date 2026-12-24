import numpy as np
import pandas as pd

from wx_models.categories import CATEGORIES
from wx_models.verify import GridMatcher, count_types, verify_grid


def test_matcher_uses_true_distance():
    # At 60N one degree of longitude is about half as long as one of latitude.
    index, near = GridMatcher(np.array([60.0, 60.6]), np.array([-99.0, -100.0]), 60).nearest(
        [60.0], [-100.0]
    )
    assert index[0] == 0
    assert near[0]


def test_verify_grid():
    lats, lons = np.array([[40.0, 40.0, 40.0]]), np.array([[-100.0, -99.0, -98.0]])
    flags = {c: np.zeros((1, 3), dtype=bool) for c in CATEGORIES}
    flags["Rain"][0] = [True, True, False]
    flags["Snow"][0] = [True, False, False]
    stations = pd.DataFrame(
        {
            "lat": [40.0, 40.0, 40.0, 40.0, 10.0],
            "lon": [-100.0, -99.0, -98.0, -99.0, -99.0],
            "types": [
                frozenset({"Rain", "Snow"}),
                frozenset(),
                frozenset({"Snow"}),
                frozenset({"Other"}),
                frozenset({"Rain"}),
            ],
        }
    )
    scores = verify_grid(flags, GridMatcher(lats, lons), stations).set_index("category")
    assert scores.loc["Rain", ["tp", "fn", "fp"]].tolist() == [1, 0, 1]
    assert scores.loc["Rain", "far"] == 0.5
    assert scores.loc["Snow", ["tp", "fn", "fp"]].tolist() == [1, 1, 0]
    assert scores.loc["Snow", "pod"] == 0.5
    assert np.isnan(scores.loc["Ice Pellets", "pod"])
    counts = count_types(flags, GridMatcher(lats, lons), stations)
    # A mix counts once, as snow. The third station's snow was missed, and the second was dry.
    assert counts.sum() == 3
    assert (counts[2, 2], counts[2, 0], counts[0, 1]) == (1, 1, 1)
