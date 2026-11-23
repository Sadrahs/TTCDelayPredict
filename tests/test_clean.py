"""Offline checks for TTC cleaning rules and the weather merge."""

import unittest

import pandas as pd
from src.data.clean import (canonical_station, clean_mode, clean_route, clean_subway_line,
                            localize, merge_weather, normalize_location, subway_cause)


class StationTests(unittest.TestCase):
    def test_subway_spellings_map_to_one_station(self):
        cases = {
            "PIONEER VILLAGE STATIO": "PIONEER VILLAGE",
            "ST GEORGE YUS STATION": "ST GEORGE",
            "KENNEDY SRT STATION TO": "KENNEDY",
            "YONGE BD STATION": "BLOOR-YONGE",
            "BLOOR STATION": "BLOOR-YONGE",
            "SHEPPARD STATION": "SHEPPARD-YONGE",
            "UNION STATION TO KING": "UNION",
            "LAWRENCE EAST TO KENNE": "LAWRENCE EAST",
            "QUEENS PARK STATION": "QUEEN'S PARK",
            "EGLINTON STATION (MIGR": "EGLINTON",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(canonical_station(raw), expected)

    def test_non_station_locations_are_not_matched(self):
        for raw in ("DAVISVILLE YARD", "SHEPPARD WEST AND KEELE", "YONGE UNIVERSITY LINE"):
            with self.subTest(raw=raw):
                self.assertIs(canonical_station(raw), pd.NA)
        self.assertEqual(canonical_station("SHEPPARD WEST STATION"), "SHEPPARD WEST")

    def test_street_locations_need_station_suffix(self):
        self.assertIs(canonical_station("QUEEN AND SPADINA", require_suffix=True), pd.NA)
        self.assertIs(canonical_station("KING", require_suffix=True), pd.NA)
        self.assertEqual(canonical_station("KENENDY STATION", require_suffix=True), "KENNEDY")
        self.assertEqual(normalize_location("Yonge & Dundas"), "YONGE AND DUNDAS")
        self.assertEqual(normalize_location("SCARBOROUGH CENTRE STA"),
                         "SCARBOROUGH CENTRE STATION")


class FieldTests(unittest.TestCase):
    def test_subway_lines(self):
        cases = {"YU": "YU", "YUS": "YU", "YU / BD": "YU/BD", "BD/YU": "YU/BD", "B/D": "BD",
                 "BD LINE 2": "BD", "SHP": "SHP", "SRT": "SRT"}
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(clean_subway_line(raw), expected)
        self.assertIs(clean_subway_line("96 WILSON"), pd.NA)

    def test_routes(self):
        self.assertEqual(clean_route("927 HIGHWAY 27"), "927")
        self.assertEqual(clean_route("32"), "32")
        for raw in ("RAD", "LINE 1", None):
            self.assertIs(clean_route(raw), pd.NA)

    def test_subway_causes(self):
        self.assertEqual(subway_cause("MUIS", "Injured or ill Customer (In Station)"),
                         "Passenger / medical")
        self.assertEqual(subway_cause("EUDO", "Door Problems - Faulty Equipment"), "Mechanical")
        self.assertEqual(subway_cause("SUDP", "Disorderly Patron"), "Security")
        self.assertEqual(subway_cause("XXXXX", pd.NA), "General / other")

    def test_local_time_handles_dst(self):
        dates = pd.Series(["2022-03-13 00:00:00", "2022-11-06 00:00:00", "2022-07-01 00:00:00"])
        stamps = localize(dates, pd.Series(["02:30", "01:30", "08:15"]))
        self.assertEqual(str(stamps[0]), "2022-03-13 03:30:00-04:00")  # nonexistent: shifted
        self.assertEqual(str(stamps[1]), "2022-11-06 01:30:00-04:00")  # ambiguous: DST
        self.assertEqual(str(stamps[2].tz_convert("UTC")), "2022-07-01 12:15:00+00:00")


class MergeTests(unittest.TestCase):
    def test_bus_rows_get_shared_schema_and_nearest_hour_weather(self):
        raw = pd.DataFrame({"Date": ["2024-01-15 00:00:00"], "Route": ["32"], "Time": ["08:40"],
                            "Day": ["Monday"], "Location": ["Eglinton Station"],
                            "Incident": ["Mechanical"], "Min Delay": ["12"], "Min Gap": ["24"],
                            "Direction": ["e"], "Vehicle": ["0"]})
        delays = clean_mode("bus", raw, {})
        self.assertEqual(delays.loc[0, "station"], "EGLINTON")
        self.assertEqual(delays.loc[0, "cause"], "Mechanical")
        self.assertEqual(delays.loc[0, "direction"], "E")
        self.assertIs(delays.loc[0, "vehicle"], pd.NA)
        # 08:40 EST = 13:40 UTC, nearest hour 14:00 UTC (09:00 LST).
        hours = pd.date_range("2024-01-15 13:00", periods=2, freq="h", tz="UTC")
        hourly = pd.DataFrame({"hour_utc": hours, "temp_c": [-5.0, -4.0]})
        daily = pd.DataFrame({"date_local": [pd.Timestamp("2024-01-15").date()],
                              "day_snow_cm": [3.2]})
        merged = merge_weather(delays, hourly, daily)
        self.assertEqual(merged.loc[0, "temp_c"], -4.0)
        self.assertEqual(merged.loc[0, "day_snow_cm"], 3.2)
        self.assertEqual(len(merged), 1)


if __name__ == "__main__":
    unittest.main()
