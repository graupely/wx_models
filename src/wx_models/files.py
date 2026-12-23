"""Save and find data files."""

from __future__ import annotations

import os
import threading
from pathlib import Path


def save(path: Path, content: bytes) -> Path:
    """Write a file in one step, so an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.part")
    partial.write_bytes(content)
    return partial.replace(path)


def existing(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run 'wx-models download' for this time first.")
    return path
