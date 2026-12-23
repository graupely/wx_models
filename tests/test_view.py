import pytest

from wx_models.view import build_page


def test_build_page(tmp_path):
    for name in ("accum_hrrr_20260228_19z_f006.png", "other.png"):
        (tmp_path / name).touch()
    text = build_page(tmp_path).read_text()
    assert "accum_hrrr_20260228_19z_f006.png" in text
    assert '"source": "hrrr"' in text
    assert "other.png" not in text
    assert "__PLOTS__" not in text


def test_no_plots(tmp_path):
    with pytest.raises(FileNotFoundError, match="wx-models plot"):
        build_page(tmp_path)


def test_page_lists_overlays_with_their_map(tmp_path):
    for name in ("ptype_gfs_20260228_18z_f006.png", "ptype_gfs_20260228_18z_f006_fronts.png"):
        (tmp_path / name).touch()
    text = build_page(tmp_path).read_text()
    assert '"overlays": {"fronts": "ptype_gfs_20260228_18z_f006_fronts.png"}' in text
    assert text.count('"product": "ptype"') == 1
