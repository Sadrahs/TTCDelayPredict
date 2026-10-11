# TTC Delay Predictor

Predict the likelihood and duration of TTC delays in Toronto using route or station, time, and weather.

The planned rider experience provides advice such as “leave 10 minutes earlier.” An analyst dashboard will show delay hotspots and common causes.

## Status

Initial project setup. Data collection, models, API, and frontend are planned; no predictions are available yet. See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the roadmap.

## Planned stack

- Python, pandas, and scikit-learn for data processing and baseline models
- XGBoost or LightGBM for gradient boosting
- FastAPI and Pydantic for the prediction API
- React and Leaflet for the interface and hotspot map
- pytest, Docker, and GitHub Actions for testing and delivery

## Planned data

- Toronto Open Data TTC subway, bus, and streetcar delay logs
- Environment Canada historical hourly weather

Raw downloads belong in `data/raw/` and are excluded from Git. A reproducible downloader will be added during Phase 2.

## Local setup

```sh
python3 -m venv .venv
source .venv/bin/activate
```

Dependencies and installation instructions will be added with the first implementation phase.

## Modeling approach

Train on earlier dates and evaluate on later dates. Compare classification baselines for delay occurrence and regression baselines for delay duration before adding more complex models.

Delay logs record incidents. Defining valid non-delay examples and the prediction time window is required before training a delay-probability classifier. Features must use only information available at prediction time.

## Planned API

- `POST /predict`: route/station, datetime, and weather in; delay probability and expected minutes out
- `GET /hotspots`: locations and causes with the most recorded delays

## Limitations

Model accuracy, coverage, and practical rider advice remain to be evaluated. Historical incident reporting may be incomplete, and recorded incident duration may differ from an individual rider's added travel time.
