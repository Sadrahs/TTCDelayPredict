# TTC Delay Predictor

[![tests](https://github.com/Sadrahs/TTCDelayPredict/actions/workflows/tests.yml/badge.svg)](https://github.com/Sadrahs/TTCDelayPredict/actions/workflows/tests.yml)

Predict the likelihood and duration of TTC delays in Toronto using route or station, time, and weather.

Riders pick a route or subway station and a time, and see the chance of a delay that hour compared with the route's usual rate, plus how long a delay typically lasts. Analysts see where delays happen most and why.

**Live demo:** [ttc-delay-web.onrender.com](https://ttc-delay-web.onrender.com) (API: [ttc-delay-api.onrender.com/docs](https://ttc-delay-api.onrender.com/docs)). Hosted on Render's free plan: after 15 idle minutes the API sleeps, and the first request takes about 30 seconds.

| Trip check | Delay hotspots |
|---|---|
| ![Trip check: 19% chance of a delay on 504 King, 1.3 times the usual rate](docs/screenshots/trip-check.jpg) | ![Hotspots: delay totals and a map of delays by subway station](docs/screenshots/hotspots-map.jpg) |

![Ranked delays by station, route, and cause](docs/screenshots/hotspots-charts.jpg)

## Status

Complete for 2022–2024 data: download, cleaning, exploratory analysis, features, and models (LightGBM, tested on 2024), served by a FastAPI backend and a React front-end, packaged with Docker, and tested in GitHub Actions. See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the phases.

## Stack

- Python, pandas, and scikit-learn for data processing and baseline models
- LightGBM for gradient boosting, SHAP for explanations, imbalanced-learn for the SMOTE comparison
- FastAPI and Pydantic for the prediction API
- React and Leaflet for the interface and hotspot map
- pytest, Vitest, Docker, and GitHub Actions for testing and delivery; Render for hosting

## Data

- Toronto Open Data TTC subway, bus, and streetcar delay logs
- Environment Canada historical hourly and daily weather
- TTC GTFS schedule feed, for station coordinates and route names

Raw downloads belong in `data/raw/` and are excluded from Git.

## Local setup

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements-api.txt` lists only what the API needs at runtime; `requirements.txt` adds the data pipeline, notebooks, and tests.

Use Python 3.11 or newer and install `curl` (included on macOS; available through Linux package managers). On macOS, LightGBM also needs OpenMP: `brew install libomp`.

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

## Build features

```sh
python -m src.features.build_features
```

The delay log records only incidents, so the feature builder creates the "no delay" examples. The unit of prediction is one **route-hour**: a bus or streetcar route, or a subway line, during one clock hour. Outputs in `data/processed/`:

- `features_hourly.parquet`: 4.7M route-hours. Task A target `delayed` is 1 when the hour has an incident with `min_delay > 0`. Delayed hours make up 3.4% for bus routes, 9.7% for streetcar routes, and 20.9% for subway lines.
- `features_incidents.parquet`: 224k delay incidents with the features of their route-hour. The Task B target is `min_delay`.
- `feature_report.json`: row counts, positive rates, missing shares, and feature groups.

Definitions:

- **Routes:** 167 bus routes, 14 streetcar routes, and 4 subway lines (YU, BD, SHP, SRT), each with at least 100 delays. Together they cover 98.9% of delays. Incidents logged on `YU/BD` count toward both lines.
- **Active window:** each route runs from its first delay to its last. A route seen within 30 days of the start or end of the data is treated as active for the whole period, so the SRT ends in July 2023.

| Group | Features | Available when predicting |
|---|---|---|
| Calendar | hour, day of week, month, weekend, Ontario holiday (including observed days), rush hour (weekdays 6–9 a.m. and 3–7 p.m.) | Always |
| Weather | temperature, wind, visibility, rain/snow/freezing flags, extreme cold (≤ −15 °C), day and previous-day rain and snow totals | From a forecast |
| Route | mode, route key | Always |
| Base rates | route delay rate over the previous 28 days; same-hour-of-day rate over the previous 28 days | With monthly data refreshes |
| Recent lags | delays on the route in the previous 1, 3, and 24 hours; delays across the mode in the previous 1 and 3 hours | Only with a live incident feed |

All lag features use strictly earlier hours. TTC open data is published monthly, not live, so the deployable model cannot use recent lags. Phase 5 trains with and without them. [`notebooks/02_features.ipynb`](notebooks/02_features.ipynb) checks class balance, calendar and weather signal, lag signal, missing values, and the duration target.

## Train models

```sh
python -m src.models.train
```

This trains every model in about 9 minutes on a laptop and writes `src/models/saved/`. The deployable files below are committed (about 5 MB) so the API image builds from the repository; other outputs stay out of Git.

- `delay_classifier.joblib`: Task A, the probability that a route-hour has a delay
- `delay_minutes.joblib`: Task B, the typical (median) length of a delay
- `metrics.json`: validation and test metrics for every model, per mode, plus the tuning and imbalance comparisons

Each bundle holds the fitted LightGBM model, its feature list, the category lists for `mode` and `route_key`, and, for Task A, a decision threshold per mode.

**Evaluation is split by time, with no shuffling.** Models are compared, tuned, and given thresholds by fitting on 2022 and validating on 2023. The chosen settings are then refit on 2022–2023 and tested once on 2024. Metrics are reported per mode, because bus routes make up 91% of route-hours. The saved models use the deployable features (calendar, weather, route, 28-day base rates). Recent-delay lags are evaluated but not deployed.

### Results on 2024

Task A: will a route-hour have a delay? PR-AUC is the headline metric because only 4.1% of route-hours are delayed; a random model scores the positive rate.

| Model | PR-AUC | ROC-AUC | Subway PR-AUC | Streetcar PR-AUC | Bus PR-AUC |
|---|---|---|---|---|---|
| Positive rate (random model) | 0.041 | 0.500 | 0.252 | 0.083 | 0.034 |
| Base rate: route's 28-day rate at this hour | 0.157 | 0.754 | 0.478 | 0.180 | 0.084 |
| Logistic regression | 0.193 | 0.800 | 0.506 | 0.200 | 0.115 |
| Random forest | 0.199 | 0.810 | 0.520 | 0.206 | 0.118 |
| **LightGBM (deployed)** | **0.201** | **0.816** | **0.522** | **0.206** | **0.120** |
| LightGBM without base rates | 0.192 | 0.808 | 0.515 | 0.202 | 0.114 |
| LightGBM with recent-delay lags | 0.203 | 0.818 | 0.524 | 0.211 | 0.123 |

Task B: how many minutes? One row per delay incident.

| Model | MAE (min) | Median absolute error | Subway MAE | Streetcar MAE | Bus MAE |
|---|---|---|---|---|---|
| Global median | 13.2 | 4.0 | 6.4 | 11.2 | 14.9 |
| Each route's median | 11.5 | 2.0 | 4.2 | 11.3 | 12.8 |
| Linear regression (log minutes) | 11.6 | 2.9 | 4.3 | 11.5 | 13.0 |
| Random forest (log minutes) | 11.8 | 3.2 | 4.4 | 11.6 | 13.2 |
| **LightGBM, L1 loss (deployed)** | **11.2** | **1.9** | **4.3** | **11.1** | **12.4** |

Findings ([`notebooks/03_modeling.ipynb`](notebooks/03_modeling.ipynb)):

- **Delay risk is predictable; delay length mostly is not.** For Task A, the model's PR-AUC is 2 to 3.5 times the positive rate in every mode. For Task B, the best model beats each route's median by only 0.3 minutes. Duration depends on the cause, which is not known in advance.
- **Probabilities are well calibrated on 2024**, even though the subway delay rate rose from about 19% to 25%. The 28-day base rates track such shifts.
- **Imbalance: no resampling.** Class weights rank hours equally well but inflate the average probability from 4% to 32%. SMOTE lowers PR-AUC from 0.198 to 0.160 on 2023. The API will show riders a probability, so calibration matters more than a balanced training set.
- **Route and time of day drive the prediction** (SHAP): the 28-day rates, route, hour, and rush hour, then weekday and holidays. Weather has a small effect per route-hour. In winter rush hours, 10 cm of snow raises predicted risk by about 4% relative, and −20 °C by 6–11%. Recent-delay lags add only 0.002 PR-AUC, so the lack of a live feed costs little.
- **Thresholds are coarse.** The per-mode F1-optimal threshold flags most subway hours (94% recall, 42% precision), so the API should report probabilities and use the threshold only to mark higher-than-usual risk.

## Reference data

```sh
python -m src.data.reference
```

This downloads the TTC GTFS schedule feed ([Toronto Open Data](https://open.toronto.ca/dataset/ttc-routes-and-schedules/), about 30 MB, to `data/raw/gtfs/`) and writes two small tables that are committed to the repository, so the steps below work without the download:

- `data/reference/stations.csv`: all 75 canonical stations with their lines and coordinates. Each point is the mean of the GTFS stops named after the station (platforms and bus bays), which all lie within a few hundred metres of each other. Stations renamed since 2024 match their new names (TMU is Dundas, Cedarvale is Eglinton West). Line 3 closed in July 2023: McCowan and Midland use the bus stops that still carry their names, and Ellesmere, which has none, uses a fixed approximate point.
- `data/reference/route_names.csv`: public names such as "504 King". A bus route with no bus name takes the name of the same number in another mode (shuttle buses replacing a streetcar). 176 of the 179 predictable routes have a name.

## Run the API

```sh
python -m src.api.lookups          # after training, after each data refresh, or a reference update
uvicorn src.api.main:app --reload  # http://127.0.0.1:8000/docs for interactive docs
```

`src.api.lookups` writes `src/models/saved/api_lookups.json`, which holds three tables the models do not contain:

- **Base rates:** each route's delay rate over the last 28 days of data, overall and by hour of day. The deployed models need them. They are as recent as the latest data (currently 2024-12-31), so refreshing the data updates them without retraining. 179 routes were still running at the end of 2024 and can be predicted; discontinued routes, such as the SRT, cannot.
- **Typical weather:** median Pearson temperature, wind, and visibility by month and hour, used when a request leaves them out.
- **Hotspots:** stations, routes, and causes with the most delays in 2022–2024, overall and per mode.
- **Stations:** every subway station with its lines, coordinates, and delay totals per mode, plus each line's stations in track order, for the station picker and the map.

Set `TTC_MODEL_DIR` to load the models and lookups from another folder, and `CORS_ORIGINS` (comma-separated) to restrict which front-end origins may call the API.

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Delay probability and typical delay length for one route and hour |
| `GET /routes?mode=` | Routes that can be predicted, with their public name and latest 28-day delay rate |
| `GET /hotspots?mode=&limit=` | Top stations, routes, and causes (`mode` is `all`, `bus`, `streetcar`, or `subway`; up to 50 rows) |
| `GET /stations?mode=` | All 75 stations with lines, coordinates, and recorded delays for the mode (zero when none) |
| `GET /health` | Readiness and the date of the base rates |

```sh
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "mode": "streetcar", "route": "504", "datetime": "2025-01-15T08:30:00",
  "weather": {"temp_c": -8, "snow": true, "day_snow_cm": 6}}'
```

```json
{
  "route_key": "streetcar:504", "mode": "streetcar", "route": "504",
  "hour_start": "2025-01-15T08:00:00-05:00",
  "delay_probability": 0.1929,
  "usual_probability": 0.1429,
  "elevated_risk": true,
  "risk_threshold": 0.1787,
  "typical_delay_minutes": 7.9,
  "weather": {"temp_c": -8.0, "wind_speed_kmh": 15.0, "visibility_km": 24.1, "is_rain": 0,
              "is_snow": 1, "is_freezing": 0, "is_extreme_cold": 0, "day_rain_mm": 0.0,
              "day_snow_cm": 6.0, "prev_day_snow_cm": 0.0},
  "weather_assumed": ["wind_speed_kmh", "visibility_km"],
  "base_rates_as_of": "2024-12-31"
}
```

Request rules:

- `mode` is `bus`, `streetcar`, or `subway`. `route` is a route number or a subway line (`YU`, `BD`, `SHP`), in any letter case. Subway stations are not modeled separately; a station picker should map each station to its line.
- `datetime` without a UTC offset is Toronto local time. The prediction covers the clock hour containing it. Daylight-saving edge times follow the cleaning rules: times in the spring-forward gap move to the next hour, and repeated fall-back times count as daylight time.
- Every `weather` field is optional. Missing temperature, wind, or visibility uses the typical value for that month and hour and is listed in `weather_assumed`. Missing rain, snow, and freezing flags and daily totals count as none. The API does not fetch forecasts.

Response fields:

- `delay_probability` is the chance of at least one delay on the route during that hour. `usual_probability` is the route's recent rate at that hour, for comparison.
- `elevated_risk` is true when the probability reaches the mode's validation F1 threshold. Thresholds are coarse (see the modeling findings), so treat this flag as a hint and rely on the probability.
- `typical_delay_minutes` is the predicted median length of a delay, if one happens. It is not an upper bound, so it is not yet suitable for "leave X minutes earlier" advice.

The API builds features with the same calendar code as training. Across 300 real route-hours from late 2024, given the same inputs, it reproduces the classifier's probabilities to within 0.0001 (the rounding in the response).

## Front-end

The React app in `frontend/` needs Node.js 20 or newer. Start the API first, then:

```sh
cd frontend
npm install
npm run dev        # http://localhost:5173, forwards /api to the API at 127.0.0.1:8000
```

- **Trip check** (`#/`): choose a bus or streetcar route, or a subway station (interchanges ask for the line), a date and time, and optional weather. The result shows the chance of a delay during that hour against the route's usual rate, the "elevated risk" hint, the typical (median) delay length, and which weather values were assumed.
- **Hotspots** (`#/hotspots`): for all modes or one mode, totals, a Leaflet map of delays by station (circle area is the count), and ranked bars for stations, routes, and causes. Hovering or focusing a bar or circle shows details, and every chart has a table view.

The map uses OpenStreetMap's standard tiles, which suit light use with attribution. For a busy deployment, set `VITE_TILE_URL` to another tile provider. `npm run build` writes a static site to `frontend/dist/`; set `VITE_API_URL` to the deployed API's URL (see `frontend/.env.example`).

## Docker

The `Dockerfile` packages the API with the committed models and lookups:

```sh
docker build -t ttc-delay-api .
docker run --rm -p 8000:8000 ttc-delay-api           # http://localhost:8000/docs
```

The image installs `requirements-api.txt` only, runs as a non-root user, and reports its health from `GET /health`. It honours `PORT` (set by most hosts) and `CORS_ORIGINS`. Rebuild it after retraining or rebuilding the lookups.

## Deploy

[`render.yaml`](render.yaml) is a Render Blueprint for both parts, on Render's free plan:

1. In Render, choose **New > Blueprint** and connect this GitHub repository.
2. Render creates `ttc-delay-api` (Docker web service) and `ttc-delay-web` (static site) and prompts for two values:
   - `CORS_ORIGINS`: the static site's URL, for example `https://ttc-delay-web.onrender.com`
   - `VITE_API_URL`: the API's URL, for example `https://ttc-delay-api.onrender.com`
3. Both redeploy on every push to `main`.

Free web services sleep after 15 idle minutes, so the first request afterwards takes about 30 seconds. The front-end is a plain static build (`frontend/dist/`) and can be hosted anywhere else, such as Netlify or Vercel, with the same `VITE_API_URL` build variable.

## Tests

```sh
python -m pytest            # or: python -m unittest discover -s tests -v
cd frontend && npm test     # front-end (Vitest)
```

GitHub Actions ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) runs both suites on every push and pull request, builds the front-end, and builds the Docker image and checks that it serves `/health`, `/predict`, and `/stations`.

The Python tests run offline and cover the downloader, the cleaning rules, the weather merge, holiday rules, the route-hour panel, leak-free lag features, the metrics, the time split, SMOTE resampling, an end-to-end training run on synthetic data, GTFS stop-to-station matching, the API lookups, request time handling (including daylight-saving edges), validation, and every endpoint against toy models. The front-end tests cover the display helpers, the API client's error handling, the trip form (including the station-to-line mapping), the result card, and the bar chart.

## Limitations

- In evaluation, the 28-day base rates end the hour before each prediction. Open data is published monthly, so in production they can be one to two months old. LightGBM without base rates (PR-AUC 0.192) is the lower bound for that case.
- The delay-minutes model predicts the median and under-predicts the average by about 9 minutes, because long diversions are not predictable from route, time, and weather. "Leave X minutes earlier" advice needs an upper quantile, not the median.
- Weather comes from one station (Pearson) and describes conditions there, not across the city.
- Historical incident reporting may be incomplete, and recorded incident duration may differ from an individual rider's added travel time.
- The deployed base rates end on 2024-12-31, the last day of the training data. Predictions for today use those rates, and routes that started later (such as Lines 5 and 6) cannot be predicted. The downloader handles the annual archives through 2024; newer data comes as combined files it does not yet read.
- Subway predictions cover a whole line during the hour, not a single station or direction.
- The front-end does not fetch weather forecasts. Leaving weather blank assumes a typical, dry hour for that month and time.
