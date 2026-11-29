"""Turn an API request into the deployed models' features and predict.

The models were trained on route-hours, so a request is mapped to the clock hour it falls in.
Calendar features come from the time, weather from the request (or typical values), and the
28-day base rates from the latest data in the lookups file.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.api.lookups import LOOKUPS_FILE, NUMERIC_WEATHER
from src.data.clean import TZ
from src.features.build_features import calendar_features
from src.models.train import set_categories

EXTREME_COLD_C = -15  # same cut-off as build_features.weather_features


class UnknownRoute(LookupError):
    """The route is not modeled, or was not running at the end of the data."""


class MissingLookup(LookupError):
    """The lookups file predates a table the request needs; rebuild it."""


def hour_start(when):
    """The Toronto clock hour containing `when`. Naive times are Toronto local time; a time in
    the spring-forward gap moves to the next valid hour, and an ambiguous fall-back time is
    read as daylight time (the same rules as the cleaning step)."""
    ts = pd.Timestamp(when)
    if ts.tzinfo is None:
        return ts.floor("h").tz_localize(TZ, ambiguous=True, nonexistent="shift_forward")
    return ts.tz_convert(TZ).floor("h", ambiguous=True, nonexistent="shift_forward")


class Predictor:
    def __init__(self, classifier, minutes, lookups):
        self.classifier, self.minutes, self.lookups = classifier, minutes, lookups
        self.rates = lookups["base_rates"]

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        return cls(joblib.load(folder / "delay_classifier.joblib"),
                   joblib.load(folder / "delay_minutes.joblib"),
                   json.loads((folder / LOOKUPS_FILE).read_text()))

    def routes(self):
        return [{"route_key": key, "mode": r["mode"], "route": r["route"],
                 "name": r.get("name"), "rate_28d": r["rate_28d"]}
                for key, r in sorted(self.rates["routes"].items())]

    def stations(self, mode):
        """Every subway station with its lines, coordinates, and recorded delays for `mode`
        (zero when none were recorded)."""
        table = self.lookups.get("stations")
        if table is None:
            raise MissingLookup("Station data is missing; rebuild the lookups with "
                                "python -m src.api.lookups")
        spots = self.lookups["hotspots"]
        empty = {"delays": 0, "delay_minutes": 0, "median_minutes": None, "top_cause": None}
        delays = table["delays"][mode]
        return {"mode": mode, "period_start": spots["period"]["start"],
                "period_end": spots["period"]["end"], "lines": table["lines"],
                "stations": [{**s, **delays.get(s["station"], empty)}
                             for s in table["stations"]]}

    def weather_features(self, weather, local_hour):
        """Model weather columns, and the readings that fell back to typical values."""
        typical = self.lookups["typical_weather"]
        values, assumed = {}, []
        for name in NUMERIC_WEATHER:
            value = getattr(weather, name)
            if value is None:
                value = typical[name][local_hour.month - 1][local_hour.hour]
                assumed.append(name)
            values[name] = float(value)
        values.update(
            is_rain=int(weather.rain), is_snow=int(weather.snow), is_freezing=int(weather.freezing),
            is_extreme_cold=int(values["temp_c"] <= EXTREME_COLD_C),
            day_rain_mm=float(weather.day_rain_mm), day_snow_cm=float(weather.day_snow_cm),
            prev_day_snow_cm=float(weather.prev_day_snow_cm))
        return values, assumed

    def features(self, request):
        """One-row feature table for the deployed models, plus details for the response."""
        route_key = f"{request.mode}:{request.route}"
        route = self.rates["routes"].get(route_key)
        if route is None:
            raise UnknownRoute(f"No model for {request.mode} route {request.route!r}. "
                               "GET /routes lists the routes that can be predicted.")
        start = hour_start(request.datetime)
        weather, assumed = self.weather_features(request.weather, start)
        hour_rate = route["hour_rates"][start.hour]
        row = calendar_features(pd.Series([start])).assign(
            **weather, mode=request.mode, route_key=route_key,
            route_rate_28d=route["rate_28d"],
            route_hour_rate_28d=np.nan if hour_rate is None else hour_rate)
        row = set_categories(row, self.classifier["categories"])
        usual = route["rate_28d"] if hour_rate is None else hour_rate
        return row, {"route_key": route_key, "hour_start": start.to_pydatetime(),
                     "weather": weather, "weather_assumed": assumed, "usual": usual}

    def predict(self, request):
        row, info = self.features(request)
        probability = float(self.classifier["model"].predict_proba(
            row[self.classifier["features"]])[0, 1])
        minutes = float(self.minutes["model"].predict(row[self.minutes["features"]])[0])
        threshold = self.classifier["thresholds"][request.mode]
        return {
            "route_key": info["route_key"], "mode": request.mode, "route": request.route,
            "hour_start": info["hour_start"],
            "delay_probability": round(probability, 4),
            "usual_probability": round(info["usual"], 4),
            "elevated_risk": probability >= threshold,
            "risk_threshold": round(threshold, 4),
            "typical_delay_minutes": round(max(minutes, 0.0), 1),
            "weather": info["weather"], "weather_assumed": info["weather_assumed"],
            "base_rates_as_of": self.rates["as_of"],
        }

    def hotspots(self, mode, limit):
        spots = self.lookups["hotspots"]
        table = spots[mode]
        return {"mode": mode, "period_start": spots["period"]["start"],
                "period_end": spots["period"]["end"], "total_delays": table["total_delays"],
                "total_delay_minutes": table["total_delay_minutes"],
                "stations": table["stations"][:limit], "routes": table["routes"][:limit],
                "causes": table["causes"][:limit]}
