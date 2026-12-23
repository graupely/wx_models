import gzip
from datetime import datetime, timezone

import numpy as np

from wx_models.mrms import coarsen, download_accum, file_url, pieces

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
