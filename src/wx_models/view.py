"""Build a small web page for browsing the plots."""

from __future__ import annotations

import io
import json
import re
from concurrent.futures import ProcessPoolExecutor
from importlib.resources import files
from pathlib import Path

from wx_models import compare
from wx_models.files import save

WORKERS = 4
OVERLAYS = ("clouds", "dry", "pressure", "freezing")
EXTRAS = ("dry", "pressure", "freezing")  # off until they are switched on
PLOT_NAME = re.compile(r"(ptype|accum|rain|snow|zr|ip)_([a-z]+)_(\d{8}_\d{2})z_f(\d+)\.png")


def _plots(output: Path) -> list[dict]:
    return [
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


def _write_page(output: Path, page: Path, plots: list[dict], bundles: dict[str, str]) -> Path:
    if not plots:
        raise FileNotFoundError("There are no plots. Run 'wx-models plot' first.")
    text = (files("wx_models") / "viewer.html").read_text(encoding="utf-8")
    path = output / compare.FILE
    compared = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    values = {"__PLOTS__": plots, "__BUNDLES__": bundles, "__COMPARED__": compared}
    for name, value in values.items():
        text = text.replace(name, json.dumps(value, separators=(",", ":")))
    page.write_text(text, encoding="utf-8")
    return page


def build_page(output: Path) -> Path:
    """Write index.html listing every plot in *output*, and the overlays that fit it."""
    return _write_page(output, output / "index.html", _plots(output), {})


def _bundle_name(plot: dict) -> str:
    """Name the bundle for a map. Each holds about 1 MB, which a phone loads quickly."""
    name = f"{plot['product']}_{plot['valid']}"
    if plot["product"] == "accum":
        return f"{name}_{'short' if plot['fxx'] <= 12 else 'long'}"
    return name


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
    such as the dry stations for each forecast length, are only stored once.
    """
    index, places, body = {}, {}, b""
    for name, image in images.items():
        if image not in places:
            places[image] = [len(body), len(image)]
            body += image
        index[name] = places[image]
    head = json.dumps(index).encode()
    return len(head).to_bytes(4, "little") + head + body


def _write_bundle(path: Path, images: list[Path]) -> None:
    save(path, pack({image.name: _webp(image) for image in images}))


def build_site(output: Path, site: Path) -> Path:
    """Write the page and its maps to *site* in few files, to be put on the web.

    What is off at first is kept apart, as it is only needed once it is switched on.
    """
    plots, contents = _plots(output), {}
    for plot in plots:
        name = _bundle_name(plot)
        contents.setdefault(name, []).append(plot["file"])
        for overlay, file in plot["overlays"].items():
            bundle = f"{name}_extras" if overlay in EXTRAS else name
            contents.setdefault(bundle, []).append(file)

    site.mkdir(parents=True, exist_ok=True)
    for path in site.glob("*.bin"):
        path.unlink()
    with ProcessPoolExecutor(WORKERS) as pool:
        paths = [site / f"{name}.bin" for name in contents]
        images = [[output / file for file in found] for found in contents.values()]
        list(pool.map(_write_bundle, paths, images))
    bundles = {image: name for name, images in contents.items() for image in images}
    return _write_page(output, site / "index.html", plots, bundles)
