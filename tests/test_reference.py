"""Checks for matching GTFS stops to canonical stations and building route names (offline)."""

import unittest

import pandas as pd
from src.data import reference
from src.data.clean import STATION_LINES


class StopStationTests(unittest.TestCase):
    def test_stop_names(self):
        cases = {
            "Pape Station": "PAPE",
            "Kennedy Station - Platform A": "KENNEDY",
            "Bloor Station - Northbound Platform": "BLOOR-YONGE",
            "York University - Northbound Platform": "YORK UNIVERSITY",
            "Bushby Dr at McCowan Rd - McCowan Rt Station": "MCCOWAN",
            "Midland Ave at Midland Station": "MIDLAND",
            "TMU Station - Southbound Platform": "DUNDAS",
            "Eglinton Ave West at Everden Rd - Cedarvale Station": "EGLINTON WEST",
            "Vaughan Metropolitan Centre Station - Subway Platform": "VAUGHAN MC",
        }
        for name, station in cases.items():
            with self.subTest(name=name):
                self.assertEqual(reference.stop_station(name), station)

    def test_non_stations(self):
        for name in ["Queen St West at Bathurst St", "Rouge Hill GO Station Loop",
                     "Queens Quay/Ferry Docks Station", "Dundas St West at Dundas West Outer Platform"]:
            with self.subTest(name=name):
                self.assertIsNone(reference.stop_station(name))


def stops_for(stations, offset=0.0):
    """Two GTFS stops per station, around a made-up point."""
    rows = []
    for i, station in enumerate(stations):
        name = station.title()
        for dlat in (-0.0005, 0.0005):
            rows.append({"stop_name": f"{name} Station", "stop_lat": str(43.7 + i * 0.001 + dlat),
                         "stop_lon": str(-79.4 + offset)})
    return pd.DataFrame(rows)


class StationsTableTests(unittest.TestCase):
    def setUp(self):
        self.names = [s for s in STATION_LINES if s not in reference.FIXED]

    def test_every_station_located(self):
        table = reference.stations(stops_for(self.names))
        self.assertEqual(len(table), len(STATION_LINES))
        row = table.set_index("station").loc["BLOOR-YONGE"]
        self.assertEqual(row.lines, "YU/BD")
        self.assertEqual(row.gtfs_stops, 2)
        self.assertAlmostEqual(row.lat, 43.7 + self.names.index("BLOOR-YONGE") * 0.001)
        self.assertEqual(table.set_index("station").loc["ELLESMERE"].gtfs_stops, 0)
        self.assertEqual(table.station.iloc[0], "VAUGHAN MC")  # line order

    def test_missing_station_fails(self):
        with self.assertRaisesRegex(ValueError, "PAPE"):
            reference.stations(stops_for([s for s in self.names if s != "PAPE"]))

    def test_far_stop_fails(self):
        stops = stops_for(self.names)
        stops.loc[0, "stop_lat"] = "43.8"  # 10 km away from its pair
        with self.assertRaisesRegex(ValueError, " m from "):
            reference.stations(stops)

    def test_outside_toronto_fails(self):
        with self.assertRaisesRegex(ValueError, "outside Toronto"):
            reference.stations(stops_for(self.names, offset=5))


class RouteNamesTests(unittest.TestCase):
    def test_route_names(self):
        routes = pd.DataFrame({"route_short_name": ["504", "29", "1", "4", "900", "X"],
                               "route_long_name": ["King", "Dufferin", "Line 1 (Yonge-University)",
                                                   "Line 4 (Sheppard)", "Airport Express", "Ferry"],
                               "route_type": ["0", "3", "1", "1", "3", "4"]})
        table = reference.route_names(routes)
        self.assertEqual(table.values.tolist(), [
            ["bus", "29", "Dufferin"], ["bus", "900", "Airport Express"],
            ["streetcar", "504", "King"],
            ["subway", "SHP", "Line 4 (Sheppard)"], ["subway", "YU", "Line 1 (Yonge-University)"]])


if __name__ == "__main__":
    unittest.main()
