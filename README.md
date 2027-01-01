# wx_models

Download, plot and view precipitation from weather models and observations.

| Plot | Models | Compared with |
|------|--------|---------------|
| `accum`: accumulated precipitation | HRRR, GFS | MRMS multi-sensor analysis |
| `ptype`: precipitation type | HRRR, GFS | ASOS station reports |

```bash
pip install -e ".[dev]"

wx-models download --valid 2026-12-22T12 2026-12-22T18 --fxx 6 12 24 48   # saves to data/
wx-models plot --valid 2026-12-22T12 2026-12-22T18 --fxx 6 12 24 48       # saves to output/
wx-models view                                                            # opens a browser
```

To keep a page up to date, run this a few times a day. It maps the last day, every 3 hours
(6 for forecasts past 48 hours), beside what was observed and the next 5 days from the latest runs, for the U.S., the West and Colorado, and
charts one airport. Maps that are already finished are kept, and old ones are removed.

```bash
wx-models refresh --station KLMO   # writes the page and its maps to site/
wx-models refresh --chart          # only updates the airport's chart
wx-models refresh --keep-days 1    # also deletes older downloads, which are several GB a day
```

Each refresh also scores the forecasts of the last day. The scores are added to
`output/scores.jsonl`, which is never cleaned up, and the page's Scores tab adds up the last
30 days. Keep that file if you move to another computer. A time that could not be scored within
a day stays missing, which the log and the Scores tab say.

`site/` is meant for a web server: `python -m http.server -d site`, for example.

In the viewer, step through valid times with the left and right arrow keys, and
through forecast lengths with up and down. Tap or click a map to enlarge it, and use
the buttons above the maps to switch clouds, dry stations, fronts, pressure and
freezing lines on or off. On the type maps, POD is the share of station reports the
model caught, FAR is the share of its forecasts with no matching report, and n is the
number of reports.

Add `--model hrrr` or `--product accum`, for example, to make only some of the plots.
Without `--valid`, the latest time is used.
Anything that cannot be downloaded or plotted is reported and skipped. GFS runs every 6
hours, so valid times of 00, 06, 12 and 18 UTC with forecast lengths in steps of 6 hours
cover both models.
HRRR forecasts end at 48 hours, and at 18 hours for runs between those times. GFS
forecasts go out to 384 hours, every 3 hours after 120.

Where no run has exactly the length asked for, a total comes from the end of the next longer
forecast, over the same hours as MRMS. GFS at 18 UTC, for example, gives its 1-hour total as
the last hour of its 6-hour forecast. The map's title says so. For maps of a run's first
hours, give the start times of the runs instead:

```bash
wx-models download --run 2026-12-22T00 2026-12-22T06 --fxx 1 3
```

## How the comparisons work

- **Accumulation** covers the whole forecast, from the start of the run to the valid
  time, so a 6-hour forecast is a 6-hour total. MRMS covers the same hours, averaged to
  about 4 km. GFS totals are added up from the average rates in its 13 km surface file.
  GFS types come from the 0.25 degree file, because the 13 km file has no type flags.
- **Types** can coincide at a station or grid point. Each type is scored on its own,
  so a rain and snow mix counts towards both. Maps show one type per point, in this
  order: freezing rain, ice pellets, snow, rain.
- Drizzle counts as rain and snow grains count as snow. Blowing and drifting snow do
  not count. Reports with hail, ice crystals or unknown precipitation are not scored.
- ASOS reports from the last 30 days come from NOAA's Aviation Weather Center. Older
  ones come from NOAA's hourly archive (GHCNh). If neither has reports for a time, the
  maps are made without stations.
- Only stations marked AO2 are used, and only while their precipitation type and
  freezing rain sensors work. Others cannot tell a dry hour from one they missed.
- Each station uses its report closest to the valid time, within 20 minutes, and the
  nearest grid point, within 5 km for HRRR and 20 km for GFS. The probability of detection (POD) and false alarm
  ratio (FAR) are saved as a CSV next to each type map.
- **Scores of amounts** are for the last 6 hours of each forecast, so that all lengths are
  compared over equally long periods, or for 1 and 3 hours at those lengths. HRRR, GFS and
  MRMS are averaged to the same 0.25 degree boxes on land in the lower 48 states. The total is the
  forecast sum over the MRMS sum. The placement score is the fractions skill score over
  5 x 5 boxes, about 40 miles each way: 1 is perfect and 0 is no overlap. It is left out when fewer
  than 20 boxes in MRMS got the amount. Only valid times of 00, 06, 12 and 18 UTC are scored,
  so that every length has a run and no hour counts twice. MRMS often misses snow in the mountains.
- **Scores of types** count each station once, by the type first in the order above. So they can
  differ slightly from the POD and FAR on the maps, where a mix counts towards each of its types.
- **Rain, not very light** is a second score of rain, which only counts model rain of 0.25 mm per hour or
  more at the valid time. Below that, stations seldom report rain, and HRRR also marks rain that fell in the
  past hour. HRRR saves rates in steps of 0.36 mm per hour, so for HRRR the limit is about 0.18. The other
  scores still count all rain. Scores from before December 26, 2026 lack it.
- **Scores by region** split the lower 48 states into NOAA's nine climate regions (`areas.py`), for
  forecasts of 6, 12, 24, 48, 72 and 120 hours. A box belongs to the state its middle is in, and a
  station to the nearest region. The page shows them on a map in the U.S. scores.
- **Scores of single forecasts** are shown with the Analysis maps, over all the hours that a map
  shows, and as a chart on the Scores tab. The map scores are in `output/map_scores.jsonl`, which is
  cleaned up with the maps and never added to the others. The typical miss is the mean absolute
  difference from MRMS over boxes where either had 0.01 inches.
- **Changes to the scoring** need a higher `VERSION` in `scores.py`. Each score is saved with it, and
  only those of the current version are added up, so that old and new ones are not mixed.
- **HRRR and GFS** are only compared over times for which both have a score.
- **95% ranges of scores** come from drawing whole days at random 4,000 times, as places and hours in
  one storm are not independent. They need 10 days with the amount or type. To say that one model is
  better, both are scored on the same drawn days, and the range of the difference must leave out zero.
  In a test with made-up scores of equal models, 6% were called different by mistake. When days are
  alike because a storm lasts, the ranges of single scores are too narrow, but that test holds up.
- **Times** on the maps and the page are Mountain time. Data files, options and the names of
  model runs use UTC. Forecast maps are for 6 AM to 9 PM Mountain, every 3 hours, and
  every 6 hours to 6 PM once HRRR has ended.
- **Forecast maps** use the newest run that both models have finished, so their totals start
  together. HRRR reaches 48 hours.
- **The airport chart** shows the last day of reports and 2 days of forecasts, at the nearest grid
  point. If the model's ground there is more than 100 m off, it uses the one of the 4 points around
  the airport that is closest in height. GFS values are from its 13 km file, except gusts, which
  only the 0.25 degree file has. A gauge without a heater can miss snow until it melts. Its zoom to the
  next 12 hours has only the newest HRRR run.
- **Winds over many days** at the airport are 7 to 12-hour forecasts, which cover each hour once, against the
  report closest to the hour, for 30 days and up to a year. Each refresh adds the hours since the last one, up to
  4 days back. The same is worked out for the other 3 grid points around the airport. Model winds are rounded like
  the reports, and under 3 knots they count as calm.
- **Profiles at stations** are 6 and 12-hour forecasts, shown on the Analysis type map every 3
  hours. GFS has none for 03, 09, 15 and 21 UTC, so its 9 and 15-hour ones are used and labelled. They are for stations that reported a type HRRR or GFS did not have, for those between
  -3 and 3 °C where both were right, and for the airport. Dry stations where a model had
  precipitation have none. They use the same grid points as the scores. For the airport, the point is
  picked by height as for its chart, but GFS profiles are from the 0.25 degree file, so that point is
  not the chart's. Pressure levels are every 25 mb up to 400 mb. GFS gives relative humidity over ice
  below -20 °C and over a mix of ice and water up to 0 °C, and the dewpoints allow for that. Heights are worked out from pressure, temperature and
  humidity, and are within about 10 m of the models' own. Each time and length takes about 110 MB of downloads.
- **Weather balloon soundings** come from the National Weather Service's coded reports. All
  sites launch for 00 and 12 UTC, and some launch extra ones, mostly for 18 UTC, which are shown on the
  closest map. They are drawn with HRRR and GFS at the launch sites, and at the airport if a site within 60 km
  has one. The reports have the levels where temperature or humidity changes direction, about 30 below
  400 mb. Heights are worked out as for the models. At launch sites, model points are picked by height
  as for the airport chart. If soundings come in late or are corrected, the profiles are
  made again at the next refresh.
- **Station markers** are thinned out where stations with the same type crowd together. The
  scores use every station.
- **Fronts, highs and lows** are analyzed by NOAA's Weather Prediction Center (WPC) every
  3 hours. They are not the model's. Of highs or lows close together, only the strongest
  is labelled. Each map uses the closest analysis and shows its time. The National Weather Service's site keeps them for 7 days, so download them by then.
- **Clouds** on the MRMS maps are from NOAA's GOES-East satellite, in infrared, which works at
  night too. They are from the first scan after the valid time, while the precipitation is a
  total over hours, so they fit short periods best. Lighter clouds have colder tops. NOAA's
  cloud mask leaves out cold ground. High clouds can show several miles from where they are,
  because the satellite looks at the U.S. from the southeast.
- **Clouds on the HRRR and GFS maps** are the model's own total cloud cover at the valid time:
  the lighter, the more of the sky is covered. That includes thin and low clouds, so do not
  compare their shade with the satellite's, only where they are.
- **Pressure and freezing lines** on the type maps are the model's own, smoothed over about
  25 km. The 850 mb line is left out where the ground is above that level.
- Types are the model's own flags at the valid time, not an average over the forecast.

## Code

- `models.py`, `mrms.py`, `asos.py`, `wpc.py`, `satellite.py`: download and read each source
- `web.py`, `files.py`: web requests that are tried again, and saving files
- `categories.py`: precipitation types and METAR decoding
- `verify.py`: match stations to the grid and score types
- `areas.py`: split the country into climate regions
- `scores.py`: score every forecast, and add up the scores over many days
- `station.py`: forecasts and reports at one airport
- `wind.py`: forecast winds against an airport's reports, over many days
- `plot.py`, `view.py`, `viewer.html`: maps, and the page to browse them
- `refresh.py`, `clock.py`: which maps to keep up to date, and Mountain time

Parts were adapted from [wx_monitor](https://github.com/graupely/wx_monitor) (MIT licence).
