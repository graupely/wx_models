import re
from datetime import datetime, timedelta, timezone

import pytest

from wx_models import asos

VALID = datetime(2026, 2, 28, 18, tzinfo=timezone.utc)
STATIONS = """GHCN_ID,LATITUDE,LONGITUDE,ELEVATION,STATE,NAME,GSN,(US)HCN_(US)CRN,WMO_ID,ICAO,ISO_CODE
USW1,40.0,-105.0,1,CO,ONE,,,,KONE,US
USW2,41.0,-105.0,1,CO,TWO,,,,KTWO,US
USW3,41.0,-105.0,1,CO,NO ICAO,,,,,US
USW4,61.0,-150.0,1,AK,ALASKA,,,,PAAA,US
"""


def row(time, remark=""):
    return f"USW1|ONE|{time:%Y-%m-%dT%H:%M:%S}|2026|{remark}|||||"


def yearly_file(hours, metars=None):
    """Build an archive file with a row every 10 minutes from the start of the year."""
    metars = metars or {}
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    times = [start + timedelta(minutes=10 * i) for i in range(hours * 6)]
    lines = ["STATION|Station_name|DATE", *(row(t, metars.get(t, "")) for t in times)]
    return ("\n".join(lines) + "\n").encode()


@pytest.fixture
def serve(requests_mock):
    """Serve files the way S3 does, honouring byte ranges."""

    def add(url, content):
        def answer(request, context):
            first, last = map(int, re.findall(r"\d+", request.headers["Range"]))
            context.status_code = 206
            context.headers["Content-Range"] = f"bytes {first}-{last}/{len(content)}"
            return content[first : last + 1]

        requests_mock.get(url, content=answer)

    requests_mock.get(f"{asos.ARCHIVE_URL}/doc/ghcnh-station-list.csv", text=STATIONS)
    return add


@pytest.mark.parametrize("chunk", [150, 997, 10**7])
@pytest.mark.parametrize("hour", [0, 1, 700, 1390])
def test_rows_between_finds_every_row(serve, monkeypatch, chunk, hour):
    monkeypatch.setattr(asos, "CHUNK", chunk)
    serve("https://example.com/file", yearly_file(1400))
    start = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(hours=hour)
    end = start + timedelta(minutes=40)
    rows = asos.rows_between(asos.requests.Session(), "https://example.com/file", start, end)
    expected = [row(start + timedelta(minutes=10 * i)).encode() for i in range(5)]
    assert rows == (expected, True)


def test_rows_between_when_the_file_stops_early(serve):
    serve("https://example.com/file", yearly_file(24))
    session = asos.requests.Session()
    assert asos.rows_between(session, "https://example.com/file", VALID, VALID) == ([], False)


@pytest.mark.parametrize(
    ("metar", "expected"),
    [
        ("KONE 281753Z 00000KT 2SM -RASN OVC010 01/00 A2990 RMK AO2 P0001", {"Rain", "Snow"}),
        ("KONE 281753Z AUTO 00000KT 10SM CLR 01/00 A2990 RMK AO2", set()),
        ("KONE 281753Z 00000KT 10SM CLR 01/00 A2990 RMK AO2 SNB15 $", set()),
        ("KONE 281753Z AUTO 00000KT 10SM CLR 01/00 A2990 RMK AO1", None),
        ("KONE 281753Z AUTO 00000KT 10SM CLR 01/00 A2990 RMK AO2 PWINO $", None),
        ("KONE 281753Z 00000KT 5SM RA OVC010 01/00 A2990 RMK AO2 FZRANO=", None),
        ("KONE 281753Z 00000KT 10SM CLR 01/00 A2990", None),
    ],
)
def test_types_in_metar(metar, expected):
    assert asos.types_in_metar(metar) == expected


@pytest.fixture
def archive(monkeypatch):
    """Use the archive whatever today's date is."""
    monkeypatch.setattr(asos, "RECENT_DAYS", 0)


def test_download_and_read(archive, serve, requests_mock, tmp_path):
    metars = {
        VALID - timedelta(minutes=30): "KONE 281730Z RA RMK AO2",
        VALID - timedelta(minutes=20): "KONE 281740Z RA RMK AO2",
        VALID: "MET45METAR KONE 281800Z -SN RMK AO2",
        VALID + timedelta(minutes=10): "72565 32966 62011 10039",
    }
    serve(asos._file_url("USW1", 2026), yearly_file(1412, metars))
    requests_mock.get(asos._file_url("USW2", 2026), status_code=404)

    path = asos.download(VALID, tmp_path)
    assert path.read_text().splitlines()[1:] == [
        "KONE,2026-02-28T17:40:00+00:00,40.0,-105.0,KONE 281740Z RA RMK AO2",
        "KONE,2026-02-28T18:00:00+00:00,40.0,-105.0,KONE 281800Z -SN RMK AO2",
    ]
    stations = asos.read(VALID, tmp_path)
    assert stations["station"].tolist() == ["KONE"]
    assert stations["types"].tolist() == [{"Snow"}]


def test_midnight_at_new_year_needs_two_files(archive, serve, requests_mock, tmp_path):
    midnight = datetime(2026, 1, 1, tzinfo=timezone.utc)
    late = row(midnight - timedelta(minutes=7), "KONE 312353Z -SN RMK AO2")
    serve(asos._file_url("USW1", 2025), f"STATION|Station_name|DATE\n{late}\n".encode())
    metars = {midnight + timedelta(minutes=10): "KONE 010010Z RA RMK AO2"}
    serve(asos._file_url("USW1", 2026), yearly_file(24, metars))
    for year in (2025, 2026):
        requests_mock.get(asos._file_url("USW2", year), status_code=404)
    asos.download(midnight, tmp_path)
    assert asos.read(midnight, tmp_path)["types"].tolist() == [{"Snow"}]


def test_download_before_the_archive_catches_up(archive, serve, tmp_path):
    for station in ("USW1", "USW2"):
        serve(asos._file_url(station, 2026), yearly_file(24))
    with pytest.raises(ValueError, match="does not reach 2026-02-28 18 UTC yet"):
        asos.download(VALID, tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.fixture
def recent(monkeypatch, requests_mock):
    """Serve one report per station every 20 minutes, with the real limit on entries."""
    monkeypatch.setattr(asos, "RECENT_DAYS", 10**6)
    monkeypatch.setattr(asos, "SECONDS_PER_REQUEST", 0)

    def answer(request, context):
        assert request.qs["date"] == ["20260228_1820"]
        entries = [
            {
                "icaoId": station.upper(),
                "obsTime": int((VALID + timedelta(minutes=minutes)).timestamp()),
                "rawOb": f"METAR {station.upper()} 281800Z -SN RMK AO2",
            }
            for station in request.qs["ids"][0].split(",")
            for minutes in (-40, -20, 0, 20)
        ]
        return entries[: asos.MAX_REPORTS]

    return requests_mock.get(asos.RECENT_URL, json=answer)


def test_recent_reports(recent, serve, tmp_path):
    asos.download(VALID, tmp_path)
    stations = asos.read(VALID, tmp_path)
    assert stations["station"].tolist() == ["KONE", "KTWO"]
    assert stations["lat"].tolist() == [40, 41]
    assert set(stations["valid"]) == {VALID}
    assert stations["types"].tolist() == [{"Snow"}, {"Snow"}]


def test_recent_reports_are_complete_past_the_limit(recent, monkeypatch):
    monkeypatch.setattr(asos, "MAX_REPORTS", 10)
    stations = [{"ICAO": f"K{i:03}", "LATITUDE": "40", "LONGITUDE": "-100"} for i in range(9)]
    reports = asos.recent_reports(asos.requests.Session(), stations, VALID)
    assert len(set(reports)) == len(reports) == 9 * 3


def test_no_recent_reports(serve, monkeypatch, requests_mock, tmp_path):
    monkeypatch.setattr(asos, "RECENT_DAYS", 10**6)
    monkeypatch.setattr(asos, "SECONDS_PER_REQUEST", 0)
    requests_mock.get(asos.RECENT_URL, status_code=204)
    with pytest.raises(ValueError, match="no ASOS reports"):
        asos.download(VALID, tmp_path)
