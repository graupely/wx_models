"""Build a small web page for browsing the plots."""

from __future__ import annotations

import base64
import io
import json
import re
from datetime import datetime, timedelta, timezone
from importlib.resources import files
from pathlib import Path

from wx_models import scores
from wx_models.clock import MOUNTAIN

OVERLAYS = ("clouds", "dry", "pressure", "freezing", "fronts")
EXTRAS = ("dry", "pressure", "freezing")  # off until they are switched on
PLOT_NAME = re.compile(r"(ptype|accum)_([a-z]+)_(\d{8}_\d{2})z_f(\d+)(?:_(colorado))?\.png")
# Past maps are bundled by forecast length in hours, so a phone loads about 1 MB at a time.
LENGTHS = {"short": 12, "medium": 48, "long": 1000}


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _plots(output: Path) -> list[dict]:
    return [
        {
            "file": path.name,
            "product": match[1],
            "source": match[2],
            "valid": match[3],
            "fxx": int(match[4]),
            "region": match[5] or "us",
            "overlays": {
                name: overlay.name
                for name in OVERLAYS
                if (overlay := path.with_name(f"{path.stem}_{name}.png")).exists()
            },
        }
        for path in sorted(output.glob("*.png"))
        if (match := PLOT_NAME.fullmatch(path.name))
    ]


def _write_page(output: Path, page: Path, plots: list[dict], bundles: dict[str, str]) -> Path:
    series = next(iter(sorted(output.glob("series_*.json"))), None)
    text = (files("wx_models") / "viewer.html").read_text(encoding="utf-8")
    for name, value in {
        "__PLOTS__": plots,
        "__BUNDLES__": bundles,
        "__FORECAST__": _read_json(output / "forecast.json"),
        "__SERIES__": series and _read_json(series),
        "__SCORES__": scores.summarize(output / scores.FILE),
    }.items():
        text = text.replace(name, json.dumps(value, separators=(",", ":")).replace("</", "<\\/"))
    page.write_text(text, encoding="utf-8")
    return page


def build_page(output: Path) -> Path:
    """Write index.html listing every plot in *output*, and the overlays that fit it."""
    plots = _plots(output)
    if not plots:
        raise FileNotFoundError(f"No plots in {output}. Run 'wx-models plot' first.")
    return _write_page(output, output / "index.html", plots, {})


def _bundle_name(plot: dict, run: str | None) -> str:
    """Name the bundle for a map: one day of a forecast, or one valid time in the past."""
    valid = datetime.strptime(plot["valid"], "%Y%m%d_%H").replace(tzinfo=timezone.utc)
    kind = f"{plot['region']}_{plot['product']}"
    if f"{valid - timedelta(hours=plot['fxx']):%Y%m%d_%H}" == run:
        return f"ahead_{kind}_{valid.astimezone(MOUNTAIN):%Y%m%d}"
    length = next(name for name, most in LENGTHS.items() if plot["fxx"] <= most)
    return f"past_{kind}_{plot['valid']}_{length}"


def build_site(output: Path, site: Path) -> Path:
    """Write the page and its maps to *site* in few files, to be put on the web.

    Each bundle is a JSON file of WebP images in base64. What is
    off at first is kept apart, as it is only needed once it is switched on.
    """
    from PIL import Image

    forecast = _read_json(output / "forecast.json") or {}
    plots, contents = _plots(output), {}
    for plot in plots:
        name = _bundle_name(plot, forecast.get("run"))
        contents.setdefault(name, []).append(plot["file"])
        for overlay, file in plot["overlays"].items():
            bundle = f"{name}_extras" if overlay in EXTRAS else name
            contents.setdefault(bundle, []).append(file)

    site.mkdir(parents=True, exist_ok=True)
    for old in site.glob("*.json"):
        if old.stem not in contents:
            old.unlink()
    for name, images in contents.items():
        path = site / f"{name}.json"
        newest = max((output / image).stat().st_mtime for image in images)
        if path.exists() and path.stat().st_mtime >= newest:
            known = json.loads(path.read_text())
            if list(known) == images:
                continue
        packed = {}
        for image in images:
            buffer = io.BytesIO()
            with Image.open(output / image) as picture:
                mode = "RGB" if image in {plot["file"] for plot in plots} else "RGBA"
                picture.convert(mode).save(buffer, "WEBP", lossless=True, quality=60, method=2)
            packed[image] = base64.b64encode(buffer.getvalue()).decode()
        path.write_text(json.dumps(packed))
    bundles = {image: name for name, images in contents.items() for image in images}
    return _write_page(output, site / "index.html", plots, bundles)
