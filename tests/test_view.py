import io
import json
import os

import pytest
from PIL import Image

from wx_models.view import build_page, build_site, pack, read_index


def test_build_page(tmp_path):
    for name in ("accum_hrrr_20260228_19z_f006.png", "other.png"):
        (tmp_path / name).touch()
    text = build_page(tmp_path).read_text()
    assert "accum_hrrr_20260228_19z_f006.png" in text
    assert '"source":"hrrr"' in text
    assert "other.png" not in text
    assert "__PLOTS__" not in text


def test_no_plots(tmp_path):
    with pytest.raises(FileNotFoundError, match="wx-models plot"):
        build_page(tmp_path)


def test_page_lists_overlays_with_their_map(tmp_path):
    names = ("ptype_gfs_20260228_18z_f006", "accum_mrms_20260228_18z_f001")
    for name in (
        f"{names[0]}.png",
        f"{names[0]}_fronts.png",
        f"{names[1]}.png",
        f"{names[1]}_clouds.png",
    ):
        (tmp_path / name).touch()
    text = build_page(tmp_path).read_text()
    assert '"overlays":{"fronts":"ptype_gfs_20260228_18z_f006_fronts.png"}' in text
    assert '"overlays":{"clouds":"accum_mrms_20260228_18z_f001_clouds.png"}' in text
    assert text.count('"product":"ptype"') == 1


def test_site_bundles_maps_by_day_and_leaves_extras_apart(tmp_path):
    output, site = tmp_path / "output", tmp_path / "site"
    output.mkdir()
    ahead, past = "ptype_gfs_20261224_01z_f013_colorado", "accum_gfs_20261223_00z_f072"
    for name in (ahead, f"{ahead}_pressure", f"{ahead}_fronts", past):
        Image.new("RGBA", (4, 4), (227, 26, 28, 255)).save(output / f"{name}.png")
    (output / "forecast.json").write_text('{"made": 0, "run": "20261223_12"}')
    site.mkdir()
    (site / "old.bin").touch()

    text = build_site(output, site).read_text()
    assert {path.stem for path in site.glob("*.bin")} == {
        "ahead_colorado_ptype_20261223",  # still the 23rd in Colorado
        "ahead_colorado_ptype_20261223_extras",
        "past_us_accum_20261223_00_long",
    }
    assert f'"{past}.png":"past_us_accum_20261223_00_long"' in text
    bundle = site / "ahead_colorado_ptype_20261223.bin"
    index = read_index(bundle)
    assert list(index) == [f"{ahead}.png", f"{ahead}_fronts.png"]
    body = bundle.read_bytes()[4 + int.from_bytes(bundle.read_bytes()[:4], "little") :]
    first, size = index[f"{ahead}.png"]
    image = Image.open(io.BytesIO(body[first : first + size]))
    assert image.convert("RGB").getpixel((0, 0)) == (227, 26, 28)  # colours are exact

    before = (site / "past_us_accum_20261223_00_long.bin").stat().st_mtime_ns
    build_site(output, site)
    assert (site / "past_us_accum_20261223_00_long.bin").stat().st_mtime_ns == before


def test_page_charts_the_airport_updated_last(tmp_path):
    (tmp_path / "accum_hrrr_20260228_18z_f006.png").touch()
    for age, station in enumerate(("KLMO", "KDEN")):
        path = tmp_path / f"series_{station}.json"
        path.write_text(json.dumps({"station": station}))
        os.utime(path, (1000 - age, 1000 - age))
    (tmp_path / "wind_KLMO.json").write_text('{"lengths":[7,12]}')
    text = build_page(tmp_path).read_text()
    assert 'const airport = {"station":"KLMO"};' in text
    assert 'const winds = {"lengths":[7,12]};' in text


def test_same_images_are_packed_once():
    packed = pack({"a": b"one", "b": b"two", "c": b"one"})
    assert packed.endswith(b"onetwo")
    assert packed.count(b"one") == 1
    assert b'"a": [0, 3], "b": [3, 3], "c": [0, 3]' in packed


def test_page_adds_up_scores(tmp_path):
    (tmp_path / "accum_hrrr_20260228_18z_f006.png").touch()
    assert "const scores = null;" in build_page(tmp_path).read_text()
    record = {"model": "hrrr", "valid": "20260228_18", "kind": "types", "fxx": 6, "region": "us",
              "counts": [[3, 1], [0, 2]]}  # fmt: skip
    (tmp_path / "scores.jsonl").write_text(json.dumps(record))
    text = build_page(tmp_path).read_text()
    assert '"counts":[[3,1],[0,2]]' in text


def test_site_has_the_profiles_of_the_times_on_show(tmp_path):
    from PIL import Image

    output, site = tmp_path / "output", tmp_path / "site"
    output.mkdir()
    site.mkdir()
    Image.new("RGB", (4, 4)).save(output / "ptype_hrrr_20261224_12z_f006.png")
    (output / "profiles_20261224_12_f6.json").write_text("{}")
    (site / "profiles_20261223_12_f6.json").write_text("{}")
    page = build_site(output, site).read_text()
    assert 'profileFiles = {"20261224_12":{"6":"profiles_20261224_12_f6.json"}}' in page
    assert [path.name for path in site.glob("profiles_*")] == ["profiles_20261224_12_f6.json"]
