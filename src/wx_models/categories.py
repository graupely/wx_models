"""Shared precipitation type categories and METAR present-weather decoding.

A station or grid point can hold several types at once, so types are kept as
sets or boolean arrays. ``dominant`` reduces them to one, for display only.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

import numpy as np

RAIN = "Rain"
SNOW = "Snow"
FREEZING_RAIN = "Freezing Rain"
ICE_PELLETS = "Ice Pellets"
CATEGORIES = (RAIN, SNOW, FREEZING_RAIN, ICE_PELLETS)

# Precipitation that was observed but fits none of the categories.
OTHER = "Other"

# Highest priority first.
DISPLAY_PRIORITY = (FREEZING_RAIN, ICE_PELLETS, SNOW, RAIN)

_PHENOMENA = {
    "RA": RAIN,
    "DZ": RAIN,
    "SN": SNOW,
    "SG": SNOW,
    "PL": ICE_PELLETS,
    "GR": OTHER,
    "GS": OTHER,
    "IC": OTHER,
    "UP": OTHER,
}
_GROUP = re.compile(r"[+-]?(MI|PR|BC|DR|BL|SH|TS|FZ)?((?:" + "|".join(_PHENOMENA) + r")+)")


def decode_metar(wxcodes: str) -> frozenset[str]:
    """Return every precipitation type in a METAR present-weather string.

    Weather in the vicinity (VC) and blowing or drifting snow (BL, DR) is not
    precipitation falling at the station, so it is ignored.
    """
    found = set()
    for token in wxcodes.upper().split():
        match = _GROUP.fullmatch(token)
        if match is None or match[1] in ("BL", "DR"):
            continue
        codes = match[2]
        for code in (codes[i : i + 2] for i in range(0, len(codes), 2)):
            if match[1] == "FZ" and code in ("RA", "DZ"):
                found.add(FREEZING_RAIN)
            else:
                found.add(_PHENOMENA[code])
    return frozenset(found)


def dominant(flags: Mapping[str, np.ndarray]) -> np.ndarray:
    """Reduce boolean arrays to one code: 0 for none, else CATEGORIES index + 1."""
    result = np.zeros(np.shape(flags[RAIN]), dtype=np.int8)
    for category in reversed(DISPLAY_PRIORITY):
        result[np.asarray(flags[category], dtype=bool)] = CATEGORIES.index(category) + 1
    return result
