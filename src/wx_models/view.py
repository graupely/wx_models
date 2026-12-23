"""Build a small web page for browsing the plots."""

from __future__ import annotations

import json
import re
from importlib.resources import files
from pathlib import Path

OVERLAYS = ("pressure", "freezing", "fronts")
PLOT_NAME = re.compile(r"(ptype|accum)_(\w+)_(\d{8}_\d{2})z_f(\d+)\.png")


def build_page(output: Path) -> Path:
    """Write index.html listing every plot in *output*, and the overlays that fit it."""
    plots = [
        {
            "file": path.name,
            "product": match[1],
            "source": match[2],
            "valid": match[3],
            "fxx": int(match[4]),
            "overlays": {
                name: overlay.name
                for name in OVERLAYS
                if (overlay := path.with_name(f"{path.stem}_{name}.png")).exists()
            },
        }
        for path in sorted(output.glob("*.png"))
        if (match := PLOT_NAME.fullmatch(path.name))
    ]
    if not plots:
        raise FileNotFoundError(f"No plots in {output}. Run 'wx-models plot' first.")
    template = (files("wx_models") / "viewer.html").read_text(encoding="utf-8")
    page = output / "index.html"
    page.write_text(template.replace("__PLOTS__", json.dumps(plots)), encoding="utf-8")
    return page
