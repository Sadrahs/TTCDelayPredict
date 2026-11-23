# TTC Delay Predictor

Predict the likelihood and duration of TTC delays in Toronto using route or station, time, and weather.

The planned rider experience provides advice such as “leave 10 minutes earlier.” An analyst dashboard will show delay hotspots and common causes.

## Status

Data collection, cleaning, and exploratory analysis are complete for 2022–2024. Features, models, API, and frontend are planned; no predictions are available yet. See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the roadmap.

## Planned stack

- Python, pandas, and scikit-learn for data processing and baseline models
- XGBoost or LightGBM for gradient boosting
- FastAPI and Pydantic for the prediction API
- React and Leaflet for the interface and hotspot map
- pytest, Docker, and GitHub Actions for testing and delivery

## Planned data

- Toronto Open Data TTC subway, bus, and streetcar delay logs
- Environment Canada historical hourly and daily weather

Raw downloads belong in `data/raw/` and are excluded from Git.

## Local setup

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use Python 3.11 or newer and install `curl` (included on macOS; available through Linux package managers).

## Download the data

From the repository root, with the virtual environment activated:

```sh
python src/data/download.py --start-year 2022 --end-year 2024
```

This downloads three complete calendar years for subway, bus, and streetcar delays from [Toronto Open Data](https://open.toronto.ca/dataset/ttc-subway-delay-data/), the subway incident-code lookups, 36 monthly hourly weather CSVs, and three annual daily weather CSVs from [Environment and Climate Change Canada](https://climate.weather.gc.ca/). No API keys are required. The default weather station is Toronto Intl A (Pearson), station ID `51459`.

The TTC annual archives are supplied as Excel workbooks. The downloader preserves each original and exports every worksheet to a separate CSV without combining schemas or cleaning values. Blank worksheet rows are omitted; Excel dates are serialized in ISO format.

```text
data/raw/
├── manifest.json
├── ttc/{subway,bus,streetcar}/
│   ├── package.json                 # source catalogue metadata
│   ├── ttc-*-delay-data-YYYY.xlsx    # original archive
│   └── csv/*.csv                    # one CSV per worksheet
├── ttc/subway/codes/                # subway incident-code descriptions
└── weather/
    ├── hourly-51459-YYYY-MM.csv
    └── daily-51459-YYYY.csv         # daily rain, snow, and precipitation totals
```

Existing downloads are validated and reused. Rerun the same command after an interruption; use `--force` to refresh source files. `--output-dir PATH` changes the destination and `--station-id ID` selects another ECCC station. Annual TTC archives from 2018 through 2024 are supported; the combined resources used from 2025 onward are outside this downloader's scope.

The manifest records source URLs, SHA-256 hashes, file sizes, exported worksheet row counts, weather station details, and the run time. Source providers can revise historical data, so preserve the downloaded files and manifest to retain an exact snapshot.

Weather timestamps labeled `Date/Time (LST)` use fixed local standard time (UTC−05:00), including summer. Convert both datasets to a common timezone before joining. Pearson represents one location rather than conditions at every TTC stop. Missing weather values and quality flags are retained. Pearson does not report hourly precipitation amounts, so rain and snow amounts come from the daily files.

The initial download contains 69,311 subway, 174,557 bus, and 46,274 streetcar incident rows, plus 26,304 hourly weather rows spanning 2022–2024 without timestamp gaps.

## Clean the data

```sh
python src/data/clean.py
```

This writes `data/processed/delays.parquet` (one row per incident, all three modes, with weather), `weather_hourly.parquet`, and `cleaning_report.json` (row counts and quality checks). Main cleaning steps:

- **One schema across modes:** `mode`, `datetime_local`, `route`, `location`, `station`, `direction`, `incident_code`, `incident`, `cause`, `min_delay`, `min_gap`, `vehicle`, plus weather columns. Original route values are kept in `route_raw`.
- **Station names:** 797 raw subway spellings (truncated names, line suffixes, segments such as `UNION STATION TO KING`, and typos) map to 75 canonical stations. Interchanges are merged (`BLOOR STATION` and `YONGE BD STATION` become `BLOOR-YONGE`). Bus and streetcar locations ending in "station" are matched to the same names. Yards, carhouses, and line-wide entries have no station.
- **Lines, routes, and directions:** 36 raw subway line values reduce to `YU`, `BD`, `SHP`, `SRT`, or `YU/BD`. Bus and streetcar routes keep the route number. Directions outside N/S/E/W/B become missing.
- **Causes:** subway codes get descriptions from the TTC code lookups. Subway, bus, and streetcar incidents share one set of 12 cause categories.
- **Time:** TTC times are Toronto wall-clock time and are localized to `America/Toronto`. DST overlaps resolve to daylight time, and times in the spring-forward gap shift forward one hour.
- **Weather:** each incident gets the nearest-hour Pearson observation (after converting both sources to UTC) and that day's rain and snow totals. Weather conditions are fully reported only every three hours, so the last report carries forward up to two hours.
- **Duplicates:** 888 exact duplicate rows are removed. Zero-minute entries and long durations are kept; they are handled during modeling.

## Exploratory analysis

[`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) covers the worst stations and routes, peak hours, causes, and weather and season effects. Key findings:

- Subway delays concentrate at terminals and interchanges: Bloor-Yonge, Finch, Kennedy, Eglinton, and St George. The busiest surface routes are bus 32 Eglinton West, 36 Finch West, and 52 Lawrence West, and streetcar 501 Queen and 504 King.
- Bus and streetcar delays peak from 14:00 to 17:00. Subway delays peak at 17:00 and 08:00.
- Security and passenger/medical incidents cause the most subway delays. Mechanical and operations problems cause nearly two-thirds of bus delays.
- Compared with similar hours, snow brings 24% more subway delays and 18% more streetcar delays, and hours at −15 °C or colder bring 30–50% more for every mode. Weather changes how often delays happen, not how long they last.
- Diversions log very long durations (bus median 68 minutes), which matters for predicting delay minutes.

## Modeling approach

Train on earlier dates and evaluate on later dates. Compare classification baselines for delay occurrence and regression baselines for delay duration before adding more complex models.

Delay logs record incidents. Defining valid non-delay examples and the prediction time window is required before training a delay-probability classifier. Features must use only information available at prediction time.

## Planned API

- `POST /predict`: route/station, datetime, and weather in; delay probability and expected minutes out
- `GET /hotspots`: locations and causes with the most recorded delays

## Tests

```sh
python -m unittest discover -s tests -v
```

The tests run offline and cover the downloader, the cleaning rules, and the weather merge.

## Limitations

Model accuracy, coverage, and practical rider advice remain to be evaluated. Historical incident reporting may be incomplete, and recorded incident duration may differ from an individual rider's added travel time.
