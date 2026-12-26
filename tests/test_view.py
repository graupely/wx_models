import io
import json

import pytest
from PIL import Image

from wx_models.view import build_page, build_site, pack


def test_build_page(tmp_path):
    for name in ("accum_hrrr_20260125_18z_f006.png", "other.png"):
        (tmp_path / name).touch()
    text = build_page(tmp_path).read_text()
    assert "accum_hrrr_20260125_18z_f006.png" in text
    assert '"source":"hrrr"' in text
    assert "other.png" not in text
    assert "__PLOTS__" not in text and "__BUNDLES__" not in text


def test_no_plots(tmp_path):
    with pytest.raises(FileNotFoundError, match="wx-models plot"):
        build_page(tmp_path)


def test_page_lists_overlays_with_their_map(tmp_path):
    for name in ("ptype_gfs_20260125_18z_f006", "ptype_gfs_20260125_18z_f006_dry"):
        (tmp_path / f"{name}.png").touch()
    text = build_page(tmp_path).read_text()
    assert '"overlays":{"dry":"ptype_gfs_20260125_18z_f006_dry.png"}' in text
    assert text.count('"product":"ptype"') == 1


def test_site_bundles_maps_by_time_and_leaves_extras_apart(tmp_path):
    output, site = tmp_path / "output", tmp_path / "site"
    output.mkdir()
    site.mkdir()
    (site / "old.bin").touch()
    short, long = "ptype_gfs_20260125_21z_f009", "accum_mrms_20260126_00z_f048"
    analysis = "ptype_mrms_20260125_21z_f000"
    for name in (short, f"{short}_pressure", long, f"{long}_clouds", analysis):
        Image.new("RGBA", (4, 4), (227, 26, 28, 255)).save(output / f"{name}.png")

    text = build_site(output, site).read_text()
    assert {path.stem for path in site.glob("*.bin")} == {
        "ptype_20260125_21_short",
        "ptype_20260125_21_short_extras",
        "ptype_20260125_21_analysis",
        "accum_20260126_00_long",
    }
    assert f'"{long}.png":"accum_20260126_00_long"' in text
    packed = (site / "accum_20260126_00_long.bin").read_bytes()
    start = 4 + int.from_bytes(packed[:4], "little")
    index = json.loads(packed[4:start])
    assert list(index) == [f"{long}.png", f"{long}_clouds.png"]
    first, size = index[f"{long}.png"]
    image = Image.open(io.BytesIO(packed[start + first : start + first + size]))
    assert image.convert("RGB").getpixel((0, 0)) == (227, 26, 28)  # colours are exact


def test_same_images_are_packed_once():
    packed = pack({"a": b"one", "b": b"two", "c": b"one"})
    assert packed.endswith(b"onetwo")
    assert b'"a": [0, 3], "b": [3, 3], "c": [0, 3]' in packed
