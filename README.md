# wx_models

Precipitation type diagnostics for weather models, verified against ASOS reports.

```bash
pip install -e ".[dev]"
wx-models --valid 2026-02-28T19 --fxx 1 6
pytest
```

This compares HRRR's own rain, snow, freezing rain and ice pellet flags with ASOS
present weather. It writes a map for each forecast hour, and a CSV with the
probability of detection (POD) and false alarm ratio (FAR), to `output/`.

## How types are compared

- A station or grid point can have several types at once. Each type is scored on
  its own, so a rain and snow mix counts towards both.
- Drizzle counts as rain and snow grains count as snow. Blowing and drifting snow
  do not count as precipitation.
- Reports with hail, small hail, ice crystals or unknown precipitation are not scored.
- Each station uses its report closest to the valid time, within 20 minutes, and
  the nearest grid point within 5 km.
- Maps show one type per point, in this order: freezing rain, ice pellets, snow, rain.

## Origin

Parts of this package were adapted from
[wx_monitor](https://github.com/graupely/wx_monitor) (MIT licence).
