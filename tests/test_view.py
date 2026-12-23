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
