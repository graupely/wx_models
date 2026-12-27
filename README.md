# wx_models: the storm of January 25-26, 2026

This branch looks at one storm with parts of [wx_models](https://github.com/graupely/wx_models). It downloads and maps
precipitation from the MRMS analysis, station reports, and HRRR and GFS forecasts, and builds a page to compare them side by side.

| Maps | Observed | HRRR and GFS forecasts of 6, 12, 24 and 48 hours |
|------|----------|--------------------------------------------------|
| `accum`: total | MRMS multi-sensor analysis | Total over the same hours |
| `amounts`: rain, snow, freezing rain and ice pellets | MRMS split by station types | HRRR only, split two ways |
| `ptype`: type | ASOS station reports | The model's own flags, with the reports on top |

```bash
pip install -e ".[dev]"

wx-models download   # saves about 5 GB to data/, in about 40 minutes, mostly for the station reports
wx-models plot       # saves 834 maps to output/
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
- **Observed types** are from stations, not from MRMS: its precipitation flag has no freezing rain or ice pellets.
- **ASOS reports** come from NOAA's hourly archive (GHCNh). Each station uses its report closest to the valid time, within
  20 minutes. Only stations marked AO2 are used, and only while their type and freezing rain sensors work. Markers
  are thinned out where stations with the same type crowd together.
- **HRRR amounts of each type** are liquid, not depth or ice thickness. HRRR's total is the sum of its rain, snow, graupel and
  freezing rain, to within 1%, checked on a 12-hour forecast. The main split takes snow and freezing rain from HRRR's own
  totals. Graupel counts as ice pellets in hours that end with freezing air at 2 m and air above freezing higher
  up. Other graupel is in none of the maps. Rain is the rest. As a check, a second split divides
  each hour of the total evenly among HRRR's type flags at its start and end.
- **Observed amounts of each type** are an estimate: each hour of MRMS split by the types at the 5 closest stations within
  250 km, the closer the more they count, and a report holds until the next. Automated stations cannot recognise ice
  pellets: near observers who reported them, they said snow or unknown. So an automated station only counts if no
  station within 200 km reported ice or an unknown type. Few stations have an observer at night.
- **The table under those maps** adds up the hours of stations with an observer and a working gauge. Gauges catch too little
  snow, so it also has MRMS at the same places. A gauge with an inch more than MRMS, and three times as much, is left
  out. Overlap is twice what the observed and HRRR maps have in common over their sum, on 0.25 degree boxes within 100 km of a
  station.
- **Clouds** are from the GOES-19 satellite in infrared on MRMS maps, and the model's own cloud cover on the others. They
  are for the end of the period.
- **Pressure and freezing lines** are the model's own, smoothed over about 25 km.
- **Times** are in UTC (Z) everywhere. The maps and the page add Mountain time in brackets.

There are no scores yet. The main branch has them, with fronts, balloon soundings and profiles. The sources of its
fronts and soundings only keep the last days, so they are not available for this storm.

Parts were adapted from [wx_monitor](https://github.com/graupely/wx_monitor) (MIT licence).
