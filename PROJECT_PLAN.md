# TTC Delay Predictor: Project Plan

Predict the likelihood and length of TTC delays in Toronto from route/station, time, and weather. Riders get "leave 10 minutes earlier"; city/TTC analysts get hotspots and top delay causes.

**Stack:** Python, pandas, scikit-learn, XGBoost/LightGBM, FastAPI, React, Leaflet, Docker

**Data:** Toronto Open Data (TTC subway, bus, streetcar delay logs) + Environment Canada historical hourly weather

---

## Phases

### Phase 1: Setup (day 1)
- [x] Create GitHub repo (private: `Sadrahs/TTCDelayPredict`)
- [x] Create Python venv (`.venv/`)
- [x] Add `.gitignore` (ignore `data/raw/`)
- [x] Write README skeleton: problem, goal, planned stack

### Phase 2: Data collection (days 2-3)
- [x] Download TTC subway, bus, and streetcar delay CSVs (2022–2024; originals plus CSV exports)
- [x] Download historical hourly weather (2022–2024; Toronto Pearson, ECCC station 51459)
- [x] Write `src/data/download.py` so anyone can reproduce it

### Phase 3: Cleaning and EDA (days 4-7)
- [x] Standardize columns, fix station name inconsistencies, parse dates/times (`src/data/clean.py`)
- [x] Merge weather by nearest hour (plus daily rain/snow totals)
- [x] In a notebook, answer: worst stations/routes, peak hours, top delay causes, effect of weather and season (`notebooks/01_eda.ipynb`)

### Phase 4: Features (days 8-9)
- [x] Hour, day of week, month, holiday flag, rush hour flag
- [x] Weather: temperature, snow, rain
- [x] Station/route encoding (route key and leak-free 28-day route delay rates)
- [x] Lag features (recent delays on the same line), built on a route-hour panel (`src/features/build_features.py`, `notebooks/02_features.ipynb`)

### Phase 5: Modeling (days 10-15)
- [x] Task A (classification): will a delay happen? (route-hour `delayed`)
- [x] Task B (regression): how many minutes? (incident `min_delay`)
- [x] Baselines first (28-day base rate, logistic / linear regression, route median), then random forest and LightGBM
- [x] **Time-based train/test split** (fit 2022 / validate 2023, refit 2022-2023 / test 2024), no random shuffling
- [x] Metrics: precision/recall/F1, ROC-AUC and PR-AUC for A; MAE for B; all per mode
- [x] Handle imbalance: compare class weights vs. SMOTE (chose neither: per-mode thresholds keep probabilities calibrated)
- [x] Explain with feature importance / SHAP (`src/models/train.py`, `notebooks/03_modeling.ipynb`)

### Phase 6: Backend API (days 16-18)
- [x] `POST /predict`: route + datetime + weather in; delay probability and typical minutes out (`src/api/main.py`, `src/api/predictor.py`)
- [x] `GET /hotspots`: top stations, routes, and causes, per mode; plus `GET /routes` for the route picker
- [x] Pydantic validation (`src/api/schemas.py`)
- [x] pytest tests (`tests/test_api.py`, toy models, runs offline)
- [x] Lookups for serving: latest 28-day base rates, typical weather, hotspots (`src/api/lookups.py`)

### Phase 7: Front-end (days 19-24)
- [x] React app: station/route picker, date/time picker, result card ("62% chance of delay, ~7 min") (`frontend/src/components/PredictForm.jsx`, `ResultCard.jsx`)
- [x] Hotspots dashboard (charts) (`Hotspots.jsx`, `HotspotChart.jsx`)
- [x] Toronto map with delay hotspots (Leaflet) (`DelayMap.jsx`; station coordinates from TTC GTFS via `src/data/reference.py`, served by `GET /stations`)
- [x] Vitest tests for the form, result card, chart, and API client

### Phase 8: Deploy and polish (days 25-28)
- [x] Dockerfile (API only, `requirements-api.txt`, non-root, health check; deployable models committed)
- [ ] Deploy API (Render/Railway) and front-end (Vercel/Netlify): `render.yaml` Blueprint ready for both on Render; needs connecting in Render
- [x] GitHub Actions to run tests (`.github/workflows/tests.yml`: pytest, Vitest and build, Docker smoke test)
- [ ] Final README: screenshots, results table, live link, limitations (done except the live link)

---

## Folder structure

```
ttc-delay-predictor/
├── README.md
├── PROJECT_PLAN.md
├── requirements.txt
├── requirements-api.txt
├── Dockerfile
├── render.yaml
├── .github/workflows/tests.yml
├── data/
│   ├── raw/            # downloaded CSVs (gitignored)
│   ├── processed/      # cleaned, merged data
│   └── reference/      # stations.csv, route_names.csv (committed)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_features.ipynb
│   └── 03_modeling.ipynb
├── src/
│   ├── data/
│   │   ├── download.py
│   │   ├── clean.py
│   │   └── reference.py   # station coordinates and route names from GTFS
│   ├── features/
│   │   └── build_features.py
│   ├── models/
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── saved/      # trained model files
│   └── api/
│       ├── main.py
│       ├── schemas.py
│       ├── predictor.py
│       └── lookups.py
├── tests/
│   ├── test_clean.py
│   ├── test_models.py
│   └── test_api.py
└── frontend/
    ├── package.json
    └── src/
        ├── components/ (PredictForm, ResultCard, Hotspots, HotspotChart, DelayMap)
        ├── api.js
        ├── format.js
        └── App.jsx
```

---

## Tips
- Commit after every phase so the GitHub history shows steady progress.
- Phases 1-5 alone are already a solid ML project. Post it before the front-end is done.
- Write the code yourself, so you can explain every line in interviews.
