from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from wx_models import satellite

VALID = datetime(2026, 12, 23, 18, tzinfo=timezone.utc)


def listing(folder, *starts):
    keys = [f"{folder}/2026/357/18/OR_{folder}-M6_G19_s{start}_e1_c1.nc" for start in starts]
    return "".join(f"<Contents><Key>{key}</Key></Contents>" for key in keys)


@pytest.fixture
def bucket(requests_mock):
    """Serve a listing with these scans for both products."""

    def serve(*starts):
        for folder in ("ABI-L2-CMIPC", "ABI-L2-ACMC"):
            requests_mock.get(
                f"https://noaa-goes19.s3.amazonaws.com/?prefix={folder}/2026/357/18/"
                f"OR_{folder}-M6{'C13' if folder == 'ABI-L2-CMIPC' else ''}_",
                text=listing(folder, *starts),
            )
            for start in starts:
                requests_mock.get(
                    f"https://noaa-goes19.s3.amazonaws.com/{folder}/2026/357/18/"
                    f"OR_{folder}-M6_G19_s{start}_e1_c1.nc",
                    text=start,
                )

    return serve


def test_download_takes_the_first_scan_of_the_hour(tmp_path, bucket):
    bucket("20263571806172", "20263571801172")
    assert not satellite.available(VALID, tmp_path)
    paths = satellite.download(VALID, tmp_path)
    assert [path.read_text() for path in paths] == ["20263571801172"] * 2
    assert satellite.available(VALID, tmp_path)


@pytest.mark.parametrize("starts", [(), ("20263571841172",)])
def test_download_needs_a_scan_near_the_time(starts, tmp_path, bucket):
    bucket(*starts)
    with pytest.raises(ValueError, match="no GOES-19 infrared scan for 2026-12-23 18 UTC"):
        satellite.download(VALID, tmp_path)


def test_earlier_times_use_the_satellite_before():
    assert satellite.name(VALID) == "GOES-19"
    assert satellite.name(VALID - timedelta(days=730)) == "GOES-16"


def test_read_finds_places_in_the_view(tmp_path, write_goes):
    write_goes(tmp_path, VALID, cloud=(40.0, -105.0), kelvin=233.15)
    lats, lons = np.array([40.0, 40.0, 35.0, 0.0]), np.array([-105.0, -104.0, -90.0, 100.0])
    temperatures, when = satellite.read(VALID, tmp_path, lats, lons)
    assert when == VALID + timedelta(minutes=1, seconds=17)
    assert temperatures[0] == pytest.approx(-40, abs=0.01)
    assert np.isinf(temperatures[1:3]).all()  # clear
    assert np.isnan(temperatures[3])  # on the other side of the Earth
