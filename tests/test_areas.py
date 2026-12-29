import numpy as np

from wx_models import areas, scores


def test_every_box_on_land_is_in_one_area():
    lons, lats = scores._centers()
    found = areas.split_boxes(lats, lons)
    assert (np.sum(list(found.values()), axis=0) == scores.regions()["us"]).all()


def test_stations_are_in_the_area_of_their_state():
    places = {
        "area_northwest": (47.45, -122.31),
        "area_california_nevada": (36.08, -115.15),
        "area_southwest": (39.86, -104.67),
        "area_northern_plains": (45.81, -108.54),
        "area_south": (32.90, -97.04),
        "area_upper_midwest": (44.88, -93.22),
        "area_ohio_valley": (38.75, -90.37),
        "area_southeast": (24.56, -81.76),  # Key West, which is off the drawn coast
        "area_northeast": (41.25, -70.06),  # Nantucket
    }
    found = areas.split_stations(*zip(*places.values(), strict=True))
    assert list(found) == list(places)
    assert (np.array(list(found.values())) == np.eye(len(places))).all()


def test_outlines_fit_the_map_and_hold_their_names():
    drawn = areas.outlines()
    for area in drawn["areas"]:
        points = [p.split(",") for p in area["edge"].replace("M", " ").replace("Z", " ").split()]
        x, y = np.array(points, dtype=float).T
        assert 0 <= x.min() < area["at"][0] < x.max() <= drawn["width"]
        assert 0 <= y.min() < area["at"][1] < y.max() <= drawn["height"]
