import numpy as np

from wx_models import bands


def test_miles_from_the_pacific_coast():
    places = {"Seattle": (47.6, -122.3, 0, 10), "Reno": (39.5, -119.8, 110, 160),
              "Yuma": (32.7, -114.6, 120, 170), "Denver": (39.7, -105.0, 780, 870)}  # fmt: skip
    lats, lons, low, high = np.array(list(places.values())).T
    miles = bands.miles_from_coast(lats, lons)
    assert ((miles >= low) & (miles <= high)).all()


def test_split_puts_each_place_in_one_band_of_each_kind():
    lats, lons = np.array([47.6, 39.7, 39.7]), np.array([-122.3, -105.0, -105.0])
    found = bands.split(lats, lons, np.array([0, 1609, 1609]), np.array([True, True, False]))
    assert list(found) == bands.NAMES
    assert [name for name, where in found.items() if where[0]] == ["west_height_0", "west_coast_0"]
    assert [name for name, where in found.items() if where[1]] == ["west_height_3", "west_coast_4"]
    assert not any(where[2] for where in found.values())
