"""Offline checks for calendar rules, the route-hour panel, and leak-free lag features."""

import unittest
from datetime import date

import pandas as pd
from src.features.build_features import (FEATURES, build, calendar_features, easter,
                                         ontario_holidays)

TZ = "America/Toronto"


def incident(mode, route, local_time, minutes):
    return {"mode": mode, "route": route, "datetime_local": pd.Timestamp(local_time, tz=TZ),
            "min_delay": minutes}


def weather(start_local, days):
    hours = pd.date_range(pd.Timestamp(start_local, tz=TZ).tz_convert("UTC"),
                          periods=24 * days, freq="h")
    hourly = pd.DataFrame({"hour_utc": hours, "temp_c": -20.0, "wind_speed_kmh": 10.0,
                           "visibility_km": 16.0, "is_rain": False, "is_snow": True,
                           "is_freezing": pd.NA})
    hourly["is_freezing"] = hourly.is_freezing.astype("boolean")
    dates = pd.date_range(pd.Timestamp(start_local).normalize(), periods=days + 1).date
    daily = pd.DataFrame({"date_local": dates, "day_rain_mm": 0.0,
                          "day_snow_cm": [float(i) for i in range(len(dates))]})
    return hourly, daily


class CalendarTests(unittest.TestCase):
    def test_easter(self):
        self.assertEqual(easter(2023), date(2023, 4, 9))
        self.assertEqual(easter(2024), date(2024, 3, 31))

    def test_ontario_holidays_include_observed_days(self):
        h2023 = ontario_holidays(2023)
        for day in (date(2023, 1, 2), date(2023, 2, 20), date(2023, 4, 7), date(2023, 5, 22),
                    date(2023, 7, 3), date(2023, 8, 7), date(2023, 9, 4), date(2023, 10, 9),
                    date(2023, 12, 25), date(2023, 12, 26)):
            with self.subTest(day=day):
                self.assertIn(day, h2023)
        self.assertIn(date(2022, 12, 27), ontario_holidays(2022))  # Christmas on a Sunday
        self.assertIn(date(2021, 12, 28), ontario_holidays(2021))  # Christmas on a Saturday
        self.assertIn(date(2024, 5, 20), ontario_holidays(2024))   # Victoria Day
        self.assertNotIn(date(2023, 4, 10), h2023)                 # Easter Monday

    def test_rush_hour_only_on_working_days(self):
        times = pd.Series(pd.to_datetime(
            ["2024-01-15 08:10", "2024-01-15 12:00", "2024-01-13 08:10", "2024-02-19 17:30"]
        ).tz_localize(TZ))  # Mon rush, Mon midday, Sat, Family Day
        cal = calendar_features(times)
        self.assertEqual(cal.is_rush_hour.tolist(), [1, 0, 0, 0])
        self.assertEqual(cal.is_weekend.tolist(), [0, 0, 1, 0])
        self.assertEqual(cal.is_holiday.tolist(), [0, 0, 0, 1])
        self.assertEqual(cal.hour.tolist(), [8, 12, 8, 17])


class PanelTests(unittest.TestCase):
    def setUp(self):
        rows = [incident("bus", "32", "2024-01-01 08:10", 12),
                incident("bus", "32", "2024-01-01 08:50", 5),
                incident("bus", "32", "2024-01-01 10:20", 0),   # logged, but no delay
                incident("bus", "32", "2024-01-02 07:00", 20),
                incident("subway", "YU/BD", "2024-01-01 09:05", 4),
                incident("subway", "YU", "2024-01-02 07:30", 6),
                incident("subway", "BD", "2024-01-02 06:00", 3),
                incident("bus", "999", "2024-01-01 09:00", 7),  # too sparse to model
                incident("bus", pd.NA, "2024-01-01 09:00", 7)]
        self.delays = pd.DataFrame(rows)
        hourly, daily = weather("2024-01-01 00:00", 2)
        self.panel, self.incidents, self.report = build(self.delays, hourly, daily,
                                                        min_route_delays=2)

    def row(self, route_key, local_time):
        stamp = pd.Timestamp(local_time, tz=TZ)
        match = self.panel[(self.panel.route_key == route_key)
                           & (self.panel.datetime_local == stamp)]
        self.assertEqual(len(match), 1)
        return match.iloc[0]

    def test_one_row_per_active_route_hour(self):
        self.assertEqual(sorted(self.panel.route_key.unique()),
                         ["bus:32", "subway:BD", "subway:YU"])  # bus:999 has one delay
        counts = self.panel.groupby("route_key", observed=True).size()
        self.assertTrue((counts == 48).all())
        self.assertFalse(self.panel.duplicated(["route_key", "hour_utc"]).any())

    def test_targets(self):
        eight = self.row("bus:32", "2024-01-01 08:00")
        self.assertEqual((eight.delayed, eight.n_delays, eight.delay_minutes), (1, 2, 17))
        ten = self.row("bus:32", "2024-01-01 10:00")
        self.assertEqual((ten.delayed, ten.n_incidents), (0, 1))
        self.assertEqual(self.row("subway:BD", "2024-01-01 09:00").delayed, 1)
        self.assertEqual(self.row("subway:YU", "2024-01-01 09:00").delayed, 1)

    def test_lags_use_only_earlier_hours(self):
        self.assertEqual(self.row("bus:32", "2024-01-01 08:00").route_delays_prev_1h, 0)
        self.assertEqual(self.row("bus:32", "2024-01-01 09:00").route_delays_prev_1h, 2)
        self.assertEqual(self.row("bus:32", "2024-01-01 10:00").route_delays_prev_3h, 2)
        self.assertEqual(self.row("bus:32", "2024-01-01 12:00").route_delays_prev_3h, 0)
        self.assertEqual(self.row("bus:32", "2024-01-02 07:00").route_delays_prev_24h, 2)
        # Mode lags count every bus route, including sparse and dropped ones.
        self.assertEqual(self.row("bus:32", "2024-01-01 10:00").mode_delays_prev_1h, 1)
        self.assertEqual(self.row("bus:32", "2024-01-01 10:00").mode_delays_prev_3h, 3)
        # Rates need a week of history, so a two-day panel has none yet.
        self.assertTrue(self.panel.route_rate_28d.isna().all())

    def test_weather_and_calendar_columns(self):
        row = self.row("bus:32", "2024-01-02 07:00")
        self.assertEqual((row.is_snow, row.is_freezing, row.is_extreme_cold), (1, 0, 1))
        self.assertEqual((row.day_snow_cm, row.prev_day_snow_cm), (1.0, 0.0))
        self.assertEqual(row.is_holiday, 0)
        self.assertEqual(self.row("bus:32", "2024-01-01 07:00").is_holiday, 1)
        self.assertTrue(set(FEATURES) <= set(self.panel.columns))

    def test_incident_table_has_route_hour_features(self):
        self.assertEqual(len(self.incidents), 7)  # delays on modeled routes; YU/BD twice
        first = self.incidents.iloc[0]
        self.assertEqual((first.route_key, first.min_delay, first.hour), ("bus:32", 12, 8))


if __name__ == "__main__":
    unittest.main()
