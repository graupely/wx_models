import gzip
from datetime import datetime, timezone

import numpy as np
import pytest

from wx_models.mrms import (
    coarsen,
    download_accum,
    download_ptype,
    file_url,
    pieces,
    ptype_url,
    read_accum,
    read_ptype,
)

VALID = datetime(2026, 2, 28, 19, tzinfo=timezone.utc)


def test_download_accum(tmp_path, requests_mock):
    requests_mock.get(file_url(VALID, 6), content=gzip.compress(b"GRIB"))
    (path,) = download_accum(VALID, 6, tmp_path)
    assert path.read_bytes() == b"GRIB"


def test_pieces_cover_the_period():
    assert pieces(VALID, 18) == [(VALID, 12), (VALID.replace(hour=7), 6)]


def test_coarsen():
    field = np.array([[1.0, 3.0, np.nan, 5.0], [5.0, 7.0, 5.0, 5.0]])
    np.testing.assert_array_equal(coarsen(field, 2), [[4.0, np.nan]])


def test_read_adds_pieces_and_keeps_gaps(tmp_path, write_grib):
    lats, lons = 40 - np.arange(4) / 100, 260 + np.arange(8) / 100
    first, second = np.full((4, 8), 25.4), np.full((4, 8), 50.8)
    second[0, 5] = -3  # no coverage
    write_grib(tmp_path / "mrms_accum_20260228_19z_12h.grib2", {"tp": first}, lats, lons)
    write_grib(tmp_path / "mrms_accum_20260228_07z_06h.grib2", {"tp": second}, lats, lons)
    lats, lons, precip = read_accum(VALID, 18, tmp_path)
    assert lats == pytest.approx([39.985])
    assert lons == pytest.approx([-99.985, -99.945])
    assert precip[0, 0] == pytest.approx(3, rel=1e-3)
    assert np.isnan(precip[0, 1])


def test_type_is_what_most_of_a_block_has(tmp_path, requests_mock, write_grib):
    requests_mock.get(ptype_url(VALID), content=gzip.compress(b"GRIB"))
    path = download_ptype(VALID, tmp_path)
    assert path.read_bytes() == b"GRIB"

    lats, lons = 40 - np.arange(4) / 100, 260 + np.arange(20) / 100
    flag = np.zeros((4, 20))
    flag[:, 0:4] = 3  # snow
    flag[:, 4:8] = [3, 1, 6, 10]  # mostly kinds of rain
    flag[:, 8] = 3  # a quarter is not enough
    flag[:, 12:16] = -3  # no coverage
    flag[:, 16:18] = 91
    write_grib(path, {"tp": flag}, lats, lons)
    lats, lons, flags = read_ptype(VALID, tmp_path)
    assert lats.shape == lons.shape == (1, 5)
    assert flags["Snow"].tolist() == [[True, False, False, False, False]]
    assert flags["Rain"].tolist() == [[False, True, False, False, True]]
    assert not flags["Freezing Rain"].any() and not flags["Ice Pellets"].any()
