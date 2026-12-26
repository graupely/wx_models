# wx_models: the storm of January 25-26, 2026

This branch looks at one storm with parts of [wx_models](https://github.com/graupely/wx_models). It downloads and maps
precipitation from the MRMS analysis and from HRRR and GFS forecasts, and builds a page to compare them side by side.

| Maps | MRMS | HRRR and GFS |
|------|------|--------------|
| `accum`: total | Multi-sensor analysis | Forecasts of 6, 12, 24 and 48 hours |
| `ptype`: type, with ASOS reports on top | Precipitation flag: only rain or snow | The model's own flags |

```bash
pip install -e ".[dev]"

wx-models download   # saves about 1.5 GB to data/, in about 30 minutes, mostly for the station reports
wx-models plot       # saves 354 maps to output/
wx-models view       # opens a browser
wx-models site       # packs the page and its maps in site/, to be put on the web
```

Maps are every 3 hours from 00 UTC on January 25 to 06 UTC on January 27, which covers both days in every U.S. time zone.
Add `--valid 2026-01-25T12 --fxx 24 --product accum`, for example, to make only some of them. Anything that cannot be
downloaded or plotted is reported and skipped.

In the viewer, step through valid times with the left and right arrow keys, and through forecast lengths with up and
down. Tap or click a map to enlarge it, and use the buttons to switch sources, clouds, dry stations, pressure and
freezing lines on or off.

## How the comparisons work

- **Totals** cover the same hours for all three. MRMS is averaged to about 4 km. GFS totals are added up from the average
  rates in its 13 km surface file, and its types come from the 0.25 degree file.
- **Forecast lengths:** GFS and the long HRRR runs start every 6 hours. Where no run has exactly the length asked for, a
  total comes from the end of the next longer forecast, over the same hours as MRMS, and a type from its end. The map's
  title says so. The 48-hour maps are every 6 hours, as HRRR has none in between.
- **Types** are those at the valid time. They can coincide at a station or grid point. Maps show one per point, in this
  order: freezing rain, ice pellets, snow, rain.
- **MRMS types** come from its precipitation flag, which has values for kinds of rain and for snow, but none for freezing
  rain or ice pellets. Those show as rain or snow, so compare the models with the stations there. MRMS partly
  relies on model temperatures to tell rain from snow.
- **ASOS reports** come from NOAA's hourly archive (GHCNh). Each station uses its report closest to the valid time, within
  20 minutes. Only stations marked AO2 are used, and only while their type and freezing rain sensors work. Markers
  are thinned out where stations with the same type crowd together.
- **Clouds** are from the GOES-19 satellite in infrared on MRMS maps, and the model's own cloud cover on the others. They
  are for the end of the period.
- **Pressure and freezing lines** are the model's own, smoothed over about 25 km.
- **Times** on the maps and the page are Mountain time. Options, data files and the names of model runs use UTC.

There are no scores yet. The main branch has them, with fronts, balloon soundings and profiles. The sources of its
fronts and soundings only keep the last days, so they are not available for this storm.

Parts were adapted from [wx_monitor](https://github.com/graupely/wx_monitor) (MIT licence).
