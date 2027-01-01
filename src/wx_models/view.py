"""Build a small web page for browsing the plots."""

from __future__ import annotations

import io
import json
import re
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from importlib.resources import files
from pathlib import Path

from wx_models import scores, wind
from wx_models.clock import MOUNTAIN
from wx_models.files import save

WORKERS = 4
OVERLAYS = ("clouds", "dry", "pressure", "freezing", "fronts")
EXTRAS = ("dry", "pressure", "freezing")  # off until they are switched on
PLOT_NAME = re.compile(r"(ptype|accum)_([a-z]+)_(\d{8}_\d{2})z_f(\d+)(?:_(west|colorado))?\.png")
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


def _write_page(
    output: Path,
    page: Path,
    plots: list[dict],
    bundles: dict[str, str],
    profiles: dict[str, dict[str, str]] | None = None,
) -> Path:
    from wx_models.plot import DPI, REGIONS

    # The newest, in case another airport was charted before.
    series = max(output.glob("series_*.json"), key=lambda path: path.stat().st_mtime, default=None)
    winds = series and wind.summary_path(output, series.stem.removeprefix("series_"))
    text = (files("wx_models") / "viewer.html").read_text(encoding="utf-8")
    for name, value in {
        "__PLOTS__": plots,
        "__SIZES__": {name: [round(n * DPI) for n in r.size] for name, r in REGIONS.items()},
        "__BUNDLES__": bundles,
        "__PROFILES__": profiles or {},
        "__FORECAST__": _read_json(output / "forecast.json"),
        "__SERIES__": series and _read_json(series),
        "__WINDS__": winds and _read_json(winds),
        "__SCORES__": scores.summarize(output / scores.FILE),
        "__CARDS__": scores.cards(output / scores.MAPS_FILE),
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


def _webp(path: Path) -> bytes:
    """Compress an image. Colors stay exact, as they stand for amounts and types."""
    from PIL import Image

    with Image.open(path) as picture:
        overlay = next((name for name in OVERLAYS if path.stem.endswith(f"_{name}")), None)
        picture = picture.convert("RGBA" if overlay else "RGB")
        if overlay and overlay != "clouds":
            # 16 steps are plenty for the soft edges of lines, and take a quarter less space.
            picture.putalpha(picture.getchannel("A").point(lambda alpha: round(alpha / 17) * 17))
        buffer = io.BytesIO()
        picture.save(buffer, "WEBP", lossless=True, quality=60, method=2)
    return buffer.getvalue()


def pack(images: dict[str, bytes]) -> bytes:
    """Put images in one file: the size of a JSON index (4 bytes), the index, the images.

    The index gives where each image starts after it, and its size. Images that are the same,
    such as the fronts for each forecast length, are only stored once.
    """
    index, places, body = {}, {}, b""
    for name, image in images.items():
        if image not in places:
            places[image] = [len(body), len(image)]
            body += image
        index[name] = places[image]
    head = json.dumps(index).encode()
    return len(head).to_bytes(4, "little") + head + body


def read_index(path: Path) -> dict[str, list[int]]:
    with path.open("rb") as file:
        return json.loads(file.read(int.from_bytes(file.read(4), "little")))


def _write_bundle(path: Path, images: list[Path]) -> None:
    save(path, pack({image.name: _webp(image) for image in images}))


def build_site(output: Path, site: Path) -> Path:
    """Write the page and its maps to *site* in few files, to be put on the web.

    What is off at first is kept apart, as it is only needed once it is switched on.
    """
    forecast = _read_json(output / "forecast.json") or {}
    plots, contents = _plots(output), {}
    for plot in plots:
        name = _bundle_name(plot, forecast.get("run"))
        contents.setdefault(name, []).append(plot["file"])
        for overlay, file in plot["overlays"].items():
            bundle = f"{name}_extras" if overlay in EXTRAS else name
            contents.setdefault(bundle, []).append(file)

    site.mkdir(parents=True, exist_ok=True)
    for path in site.glob("*.bin"):
        if path.stem not in contents:
            path.unlink()
    old = {}
    for name, images in contents.items():
        path = site / f"{name}.bin"
        newest = max((output / image).stat().st_mtime for image in images)
        fresh = path.exists() and path.stat().st_mtime >= newest
        if not (fresh and list(read_index(path)) == images):
            old[path] = [output / image for image in images]
    with ProcessPoolExecutor(WORKERS) as pool:
        list(pool.map(_write_bundle, old, old.values()))
    bundles = {image: name for name, images in contents.items() for image in images}

    profiles = {path.name: path for path in sorted(output.glob("profiles_*.json"))}
    for path in site.glob("profiles_*.json"):
        if path.name not in profiles:
            path.unlink()
    for name, path in profiles.items():
        save(site / name, path.read_bytes())
    by_time = {}
    for name in profiles:
        valid, _, fxx = Path(name).stem.removeprefix("profiles_").partition("_f")
        by_time.setdefault(valid, {})[fxx] = name
    return _write_page(output, site / "index.html", plots, bundles, by_time)
