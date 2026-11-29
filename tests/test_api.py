"""Offline checks for the API lookups, request-to-feature mapping, and endpoints (toy models)."""

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from src.api import lookups
from src.api.main import create_app
from src.api.predictor import hour_start
from src.models import train
from tests.test_models import toy_incidents, toy_panel

TZ = "America/Toronto"


def toy_weather():
    hours = pd.date_range("2022-01-01", "2024-12-31 23:00", freq="h", tz="UTC")
    month = hours.tz_convert(TZ).month
    return pd.DataFrame({"hour_utc": hours, "temp_c": np.where(month == 1, -5.0, 20.0),
                         "wind_speed_kmh": 10.0, "visibility_km": 16.0})


def toy_delays():
    times = pd.to_datetime(["2023-01-02 08:10", "2023-01-02 09:00", "2023-03-04 17:30",
                            "2023-05-06 12:00", "2024-02-01 07:45"]).tz_localize(TZ)
    return pd.DataFrame({
        "mode": ["subway", "subway", "subway", "bus", "bus"],
        "route": ["YU", "YU/BD", "BD", "29", "29"],
        "station": ["BLOOR-YONGE", "BLOOR-YONGE", "KENNEDY", None, "DUFFERIN"],
        "cause": ["Security", "Mechanical", "Security", "Mechanical", "Operations"],
        "min_delay": pd.array([5, 10, 0, 20, 8], dtype="Int64"),
        "datetime_local": times,
    })


def toy_reference():
    stations = pd.DataFrame({"station": ["KENNEDY", "BLOOR-YONGE", "DUFFERIN", "UNION"],
                             "lines": ["BD/SRT", "YU/BD", "BD", "YU"],
                             "lat": [43.73, 43.67, 43.66, 43.65],
                             "lon": [-79.26, -79.39, -79.43, -79.38]})
    names = pd.DataFrame({"mode": ["bus", "subway", "streetcar"], "route": ["29", "YU", "7"],
                          "name": ["Dufferin", "Line 1 (Yonge-University)", "Seven"]})
    return stations, names


def lookup_panel():
    """Hourly panel rows for the last weeks of 2024; bus:7 stops running on Dec 1."""
    hours = pd.date_range("2024-11-01", "2025-01-01", freq="h", tz="UTC", inclusive="left")
    rows = []
    for route_key, mode, end in [("bus:29", "bus", hours[-1]),
                                 ("bus:7", "bus", pd.Timestamp("2024-12-01", tz="UTC")),
                                 ("subway:YU", "subway", hours[-1])]:
        h = hours[hours <= end]
        rows.append(pd.DataFrame({"route_key": route_key, "mode": mode, "hour_utc": h}))
    panel = pd.concat(rows, ignore_index=True)
    panel["hour"] = panel.hour_utc.dt.tz_convert(TZ).dt.hour
    # Delayed only at 8 a.m., and only in December for the subway.
    panel["delayed"] = ((panel.hour == 8) & ((panel["mode"] == "bus")
                                             | (panel.hour_utc.dt.month == 12))).astype("int8")
    return panel


class HourStartTests(unittest.TestCase):
    def test_naive_time_is_toronto_local(self):
        self.assertEqual(hour_start(datetime(2025, 1, 15, 8, 45)),
                         pd.Timestamp("2025-01-15 08:00", tz=TZ))

    def test_offset_time_is_converted(self):
        self.assertEqual(hour_start(datetime(2025, 7, 4, 21, 10, tzinfo=timezone.utc)),
                         pd.Timestamp("2025-07-04 17:00", tz=TZ))

    def test_daylight_saving_edges(self):
        self.assertEqual(hour_start(datetime(2025, 3, 9, 2, 30)).isoformat(),
                         "2025-03-09T03:00:00-04:00")  # spring-forward gap
        self.assertEqual(hour_start(datetime(2025, 11, 2, 1, 30)).isoformat(),
                         "2025-11-02T01:00:00-04:00")  # repeated hour reads as daylight time


class LookupTests(unittest.TestCase):
    def test_base_rates_use_last_28_days_of_active_routes(self):
        rates = lookups.base_rates(lookup_panel())
        self.assertEqual(rates["as_of"], "2024-12-31")
        self.assertEqual(set(rates["routes"]), {"bus:29", "subway:YU"})
        yu = rates["routes"]["subway:YU"]
        self.assertEqual(yu["hour_rates"][8], 1.0)
        self.assertEqual(yu["hour_rates"][9], 0.0)
        self.assertAlmostEqual(yu["rate_28d"], 1 / 24, places=4)
        self.assertEqual((yu["mode"], yu["route"]), ("subway", "YU"))

    def test_typical_weather_by_month_and_hour(self):
        typical = lookups.typical_weather(toy_weather())
        self.assertEqual(np.shape(typical["temp_c"]), (12, 24))
        self.assertEqual(typical["temp_c"][0][12], -5.0)
        self.assertEqual(typical["temp_c"][6][12], 20.0)

    def test_hotspots(self):
        spots = lookups.hotspots(toy_delays())
        self.assertEqual(spots["period"], {"start": "2023-01-02", "end": "2024-02-01"})
        subway = spots["subway"]
        self.assertEqual(subway["total_delays"], 2)  # the zero-minute incident does not count
        self.assertEqual([s["station"] for s in subway["stations"]], ["BLOOR-YONGE"])
        routes = {r["route_key"]: r["delays"] for r in subway["routes"]}
        self.assertEqual(routes, {"subway:YU": 2, "subway:BD": 1})  # YU/BD counts for both
        causes = spots["all"]["causes"]
        self.assertEqual(causes[0], {"cause": "Mechanical", "delays": 2, "delay_minutes": 30,
                                     "median_minutes": 15.0, "share": 0.5})
        self.assertEqual(spots["bus"]["routes"][0]["top_cause"], "Mechanical")

    def test_route_names(self):
        rates = lookups.base_rates(lookup_panel(), toy_reference()[1])["routes"]
        self.assertEqual(rates["bus:29"]["name"], "Dufferin")
        self.assertEqual(rates["subway:YU"]["name"], "Line 1 (Yonge-University)")
        self.assertIsNone(lookups.base_rates(lookup_panel())["routes"]["bus:29"]["name"])

    def test_station_delays(self):
        table = lookups.station_delays(toy_delays(), toy_reference()[0])
        self.assertEqual(table["stations"][0], {"station": "KENNEDY", "lines": ["BD", "SRT"],
                                                "lat": 43.73, "lon": -79.26})
        self.assertEqual(table["delays"]["all"]["BLOOR-YONGE"]["delays"], 2)
        self.assertEqual(set(table["delays"]["bus"]), {"DUFFERIN"})
        self.assertNotIn("KENNEDY", table["delays"]["all"])  # its only incident was 0 minutes

    def test_station_delays_reject_unknown_stations(self):
        with self.assertRaises(ValueError):
            lookups.station_delays(toy_delays(), toy_reference()[0].drop(index=1))  # BLOOR-YONGE


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        panel = toy_panel()
        categories = {c: panel[c].cat.categories.tolist() for c in train.CATEGORICAL}
        incidents = train.set_categories(toy_incidents(panel), categories)
        features = train.FEATURE_SETS[train.DEPLOYED]
        common = {"features": features, "categories": categories}
        classifier = lgb.LGBMClassifier(n_estimators=30, verbose=-1).fit(
            panel[features], panel.delayed)
        regressor = lgb.LGBMRegressor(objective="l1", n_estimators=30, verbose=-1).fit(
            incidents[features], incidents.min_delay)
        cls.folder = tempfile.TemporaryDirectory()
        folder = Path(cls.folder.name)
        joblib.dump({**common, "model": classifier,
                     "thresholds": {"bus": 0.1, "streetcar": 0.2, "subway": 0.3}},
                    folder / "delay_classifier.joblib")
        joblib.dump({**common, "model": regressor}, folder / "delay_minutes.joblib")
        panel["hour_utc"] = panel.datetime_local.dt.tz_convert("UTC")
        (folder / lookups.LOOKUPS_FILE).write_text(json.dumps(
            lookups.build(panel, toy_weather(), toy_delays(), *toy_reference())))
        cls.client_context = TestClient(create_app(folder))
        cls.client = cls.client_context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_context.__exit__(None, None, None)
        cls.folder.cleanup()

    def predict(self, **body):
        return self.client.post("/predict", json={"mode": "subway", "route": "YU",
                                                  "datetime": "2025-01-15T08:30:00", **body})

    def test_predict(self):
        response = self.predict(weather={"temp_c": -20, "snow": True, "day_snow_cm": 10})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["route_key"], "subway:YU")
        self.assertEqual(body["hour_start"], "2025-01-15T08:00:00-05:00")
        self.assertTrue(0 <= body["delay_probability"] <= 1)
        self.assertEqual(body["elevated_risk"], body["delay_probability"] >= 0.3)
        self.assertGreaterEqual(body["typical_delay_minutes"], 0)
        self.assertEqual(body["weather"]["is_extreme_cold"], 1)
        self.assertEqual(body["weather"]["is_snow"], 1)
        self.assertEqual(body["weather_assumed"], ["wind_speed_kmh", "visibility_km"])
        self.assertEqual(body["base_rates_as_of"], "2024-12-31")

    def test_missing_weather_uses_typical_values(self):
        body = self.predict(datetime="2025-01-15T12:00:00").json()
        self.assertEqual(body["weather_assumed"], lookups.NUMERIC_WEATHER)
        self.assertEqual(body["weather"]["temp_c"], -5.0)
        self.assertEqual(body["weather"]["is_snow"], 0)

    def test_weather_changes_the_prediction(self):
        calm = self.predict(weather={"temp_c": 5}).json()["delay_probability"]
        snowy = self.predict(weather={"temp_c": 5, "snow": True}).json()["delay_probability"]
        self.assertGreater(snowy, calm)  # the toy target depends on snow

    def test_route_is_case_insensitive(self):
        self.assertEqual(self.predict(route=" yu ").json()["route_key"], "subway:YU")

    def test_unknown_route(self):
        response = self.predict(route="SRT")
        self.assertEqual(response.status_code, 404)
        self.assertIn("/routes", response.json()["detail"])

    def test_invalid_requests(self):
        for body in ({"mode": "ferry"}, {"datetime": "tomorrow"}, {"weather": {"temp_c": 80}},
                     {"weather": {"humidity": 50}}, {"route": ""}):
            with self.subTest(body=body):
                self.assertEqual(self.predict(**body).status_code, 422)

    def test_routes(self):
        body = self.client.get("/routes", params={"mode": "bus"}).json()
        self.assertEqual([r["route_key"] for r in body["routes"]], ["bus:29", "bus:7"])
        # bus 7 has no bus name, so it takes streetcar 7's
        self.assertEqual([r["name"] for r in body["routes"]], ["Dufferin", "Seven"])

    def test_stations(self):
        body = self.client.get("/stations", params={"mode": "bus"}).json()
        self.assertEqual(body["mode"], "bus")
        self.assertEqual([s["station"] for s in body["stations"]],
                         ["KENNEDY", "BLOOR-YONGE", "DUFFERIN", "UNION"])
        dufferin = body["stations"][2]
        self.assertEqual((dufferin["delays"], dufferin["top_cause"]), (1, "Operations"))
        self.assertEqual(body["stations"][3]["delays"], 0)
        self.assertEqual(body["lines"]["BD"], ["DUFFERIN", "BLOOR-YONGE", "KENNEDY"])  # west-east
        self.assertEqual(body["lines"]["YU"], ["UNION", "BLOOR-YONGE"])
        self.assertEqual(self.client.get("/stations", params={"mode": "x"}).status_code, 422)

    def test_hotspots(self):
        body = self.client.get("/hotspots", params={"mode": "subway", "limit": 1}).json()
        self.assertEqual(body["mode"], "subway")
        self.assertEqual(len(body["routes"]), 1)
        self.assertEqual(body["stations"][0]["station"], "BLOOR-YONGE")
        self.assertEqual(self.client.get("/hotspots", params={"limit": 0}).status_code, 422)
        self.assertEqual(self.client.get("/hotspots", params={"mode": "x"}).status_code, 422)

    def test_health(self):
        self.assertEqual(self.client.get("/health").json()["status"], "ok")


if __name__ == "__main__":
    unittest.main()
