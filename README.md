# wx_models

Download, plot and view precipitation from weather models and observations.

| Plot | Model | Compared with |
|------|-------|---------------|
| `accum`: accumulated precipitation | HRRR | MRMS multi-sensor analysis |
| `ptype`: precipitation type | HRRR's own type flags | ASOS station reports |

```bash
pip install -e ".[dev]"

wx-models download --valid 2026-02-28T19 --fxx 1 6   # saves to data/
wx-models plot --valid 2026-02-28T19 --fxx 1 6       # saves to output/
wx-models view                                       # opens the plots in a browser
```

Add `--product accum` or `--product ptype` to work with one plot only. `--valid`
takes several times. Without it, the latest hour is used.

## How the comparisons work

- **Accumulation** covers the whole forecast, from the start of the run to the valid
  time, so F06 is a 6-hour total. MRMS covers the same hours, averaged to about 4 km.
- **Types** can coincide at a station or grid point. Each type is scored on its own,
  so a rain and snow mix counts towards both. Maps show one type per point, in this
  order: freezing rain, ice pellets, snow, rain.
- Drizzle counts as rain and snow grains count as snow. Blowing and drifting snow do
  not count. Reports with hail, ice crystals or unknown precipitation are not scored.
- Each station uses its report closest to the valid time, within 20 minutes, and the
  nearest grid point within 5 km. The probability of detection (POD) and false alarm
  ratio (FAR) are saved as a CSV next to each type map.

## Code

- `hrrr.py`, `mrms.py`, `asos.py`: download and read each source
- `categories.py`: precipitation types and METAR decoding
- `verify.py`: match stations to the grid and score types
- `plot.py`, `view.py`, `viewer.html`: maps, and the page to browse them

Parts were adapted from [wx_monitor](https://github.com/graupely/wx_monitor) (MIT licence).
