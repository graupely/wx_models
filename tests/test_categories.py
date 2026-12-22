import numpy as np
import pytest

from wx_models.ptype.categories import CATEGORIES, decode_metar, dominant


@pytest.mark.parametrize(
    ("codes", "expected"),
    [
        ("", set()),
        ("M", set()),
        ("FG BR", set()),
        ("-RA BR", {"Rain"}),
        ("+TSRA", {"Rain"}),
        ("DZ", {"Rain"}),
        ("+SHSN", {"Snow"}),
        ("SG", {"Snow"}),
        ("-FZDZ", {"Freezing Rain"}),
        ("PL", {"Ice Pellets"}),
        ("SHRASN", {"Rain", "Snow"}),
        ("-RAPL", {"Rain", "Ice Pellets"}),
        ("-FZRAPL", {"Freezing Rain", "Ice Pellets"}),
        ("-FZRASN", {"Freezing Rain", "Snow"}),
        ("RA FZRA", {"Rain", "Freezing Rain"}),
        ("BLSN", set()),
        ("DRSN", set()),
        ("-SN BLSN", {"Snow"}),
        ("VCSH", set()),
        ("UP", {"Other"}),
        ("TSRAGR", {"Rain", "Other"}),
    ],
)
def test_decode_metar(codes, expected):
    assert decode_metar(codes) == expected


def test_dominant_uses_priority():
    flags = {c: np.array([True, False, False]) for c in CATEGORIES}
    flags["Rain"] = np.array([True, True, False])
    codes = dominant(flags)
    assert CATEGORIES[codes[0] - 1] == "Freezing Rain"
    assert CATEGORIES[codes[1] - 1] == "Rain"
    assert codes[2] == 0
