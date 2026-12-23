import base64
import io
import json

import pytest
from PIL import Image

from wx_models.view import build_page, build_site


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
    for name in ("ptype_gfs_20260228_18z_f006.png", "ptype_gfs_20260228_18z_f006_fronts.png"):
        (tmp_path / name).touch()
    text = build_page(tmp_path).read_text()
    assert '"overlays":{"fronts":"ptype_gfs_20260228_18z_f006_fronts.png"}' in text
    assert text.count('"product":"ptype"') == 1


def test_site_bundles_maps_by_day_and_leaves_lines_apart(tmp_path):
    output, site = tmp_path / "output", tmp_path / "site"
    output.mkdir()
    ahead, past = "ptype_gfs_20261224_01z_f013_colorado", "accum_gfs_20261223_00z_f072"
    for name in (ahead, f"{ahead}_pressure", f"{ahead}_fronts", past):
        Image.new("RGBA", (4, 4), (227, 26, 28, 255)).save(output / f"{name}.png")
    (output / "forecast.json").write_text('{"made": 0, "run": "20261223_12"}')
    site.mkdir()
    (site / "old.json").touch()

    text = build_site(output, site).read_text()
    assert {path.stem for path in site.glob("*.json")} == {
        "ahead_colorado_ptype_20261223",  # still the 23rd in Colorado
        "ahead_colorado_ptype_20261223_lines",
        "past_us_accum_20261223_00_long",
    }
    assert f'"{past}.png":"past_us_accum_20261223_00_long"' in text
    packed = json.loads((site / "ahead_colorado_ptype_20261223.json").read_text())
    assert list(packed) == [f"{ahead}.png", f"{ahead}_fronts.png"]
    image = Image.open(io.BytesIO(base64.b64decode(packed[f"{ahead}.png"])))
    assert image.convert("RGB").getpixel((0, 0)) == (227, 26, 28)  # colours are exact

    before = (site / "past_us_accum_20261223_00_long.json").stat().st_mtime_ns
    build_site(output, site)
    assert (site / "past_us_accum_20261223_00_long.json").stat().st_mtime_ns == before


def test_only_a_page_with_a_task_can_ask_for_a_refresh(tmp_path):
    Image.new("RGB", (4, 4)).save(tmp_path / "accum_gfs_20261223_00z_f006.png")
    assert "const task = null;" in build_site(tmp_path, tmp_path / "site").read_text()
    text = build_site(tmp_path, tmp_path / "site", "task_1").read_text()
    assert 'const task = "task_1";' in text
