"""Build reference tables for the API and map from the TTC GTFS schedule feed.

  data/reference/stations.csv     every canonical subway station: lines, latitude, longitude
  data/reference/route_names.csv  route number (or line code) and its public name

Station coordinates are the mean of all GTFS stops named after the station (platforms and bus
bays), so each point sits inside the station footprint. Stations renamed since 2024 are matched
by their new names. Line 3 (Scarborough RT) closed in July 2023; McCowan and Midland are placed
at the bus stops that still carry their names, and Ellesmere, which has none, at a fixed
approximate point.

The outputs are small and committed, so the API lookups can be rebuilt without this download.

Run from the repository root:  python -m src.data.reference
"""

import argparse
import io
import json
import re
import zipfile
from pathlib import Path

import pandas as pd

from src.data.clean import LINE_STATIONS, STATION_LINES, canonical_station
from src.data.download import CKAN, fetch, obtain

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "data" / "reference"
GTFS_PACKAGE = "ttc-routes-and-schedules"
GTFS_FILE = ROOT / "data" / "raw" / "gtfs" / "opendata_ttc_schedules.zip"

# GTFS names for stations renamed after the 2022-2024 delay logs.
RENAMED = {"TMU": "DUNDAS", "CEDARVALE": "EGLINTON WEST"}
# Closed stations with no GTFS stop left: (latitude, longitude), approximate.
FIXED = {"ELLESMERE": (43.7667, -79.2764)}
# GTFS subway route numbers and the line codes used in the delay logs.
SUBWAY_LINES = {"1": "YU", "2": "BD", "3": "SRT", "4": "SHP"}
ROUTE_MODES = {0: "streetcar", 1: "subway", 3: "bus"}  # GTFS route_type
# Toronto, loosely: a stop outside this box means a bad match.
BOUNDS = {"lat": (43.55, 43.90), "lon": (-79.70, -79.10)}
MAX_SPREAD_M = 600  # farthest a matched stop may lie from its station's centre


def gtfs_url():
    """Download URL of the current GTFS zip from the Toronto Open Data catalogue."""
    package = json.loads(fetch(f"{CKAN}?id={GTFS_PACKAGE}"))["result"]
    zips = [r for r in package["resources"] if r["format"].upper() == "ZIP"]
    if not zips:
        raise ValueError(f"No ZIP resource in {GTFS_PACKAGE}")
    return zips[0]["url"]


def stop_station(name):
    """The canonical station a GTFS stop name refers to, or None.

    Handles "Pape Station", "Kennedy Station - Platform A", "York University - Northbound
    Platform", "Bushby Dr at McCowan Rd - McCowan Rt Station", and
    "Midland Ave at Midland Station".
    """
    parts = [p.strip() for p in str(name).split(" - ")]
    candidates = []
    for part in parts:
        match = re.search(r"(?:.* at |^)(.+?) Station$", part, flags=re.I)
        if match:
            candidates.append(match.group(1))
    if len(parts) > 1 and re.search(r"\bPlatform\b", parts[-1], flags=re.I):
        candidates.append(re.sub(r" Station$", "", parts[0], flags=re.I))
    for candidate in candidates:
        key = candidate.upper()
        key = RENAMED.get(key, key)
        station = canonical_station(f"{key} STATION", require_suffix=True)
        if pd.notna(station):
            return station
    return None


def stations(stops):
    """One row per canonical station: lines, lat, lon, and the GTFS stops averaged."""
    stops = stops.assign(station=stops.stop_name.map(stop_station),
                         lat=stops.stop_lat.astype(float), lon=stops.stop_lon.astype(float))
    matched = stops.dropna(subset=["station"])
    table = matched.groupby("station").agg(lat=("lat", "mean"), lon=("lon", "mean"),
                                           gtfs_stops=("lat", "size"))
    for station, (lat, lon) in FIXED.items():
        if station not in table.index:
            table.loc[station] = [lat, lon, 0]
    missing = sorted(set(STATION_LINES) - set(table.index))
    if missing:
        raise ValueError(f"No GTFS stops for stations: {missing}")

    # Every matched stop should sit near its station; a far one means a wrong name match.
    centre = table.loc[matched.station, ["lat", "lon"]].to_numpy()
    metres = ((matched[["lat", "lon"]].to_numpy() - centre)
              * [111_000, 80_000]) ** 2  # degrees to metres at Toronto's latitude
    spread = pd.Series(metres.sum(axis=1) ** 0.5, index=matched.index)
    if spread.max() > MAX_SPREAD_M:
        far = matched.loc[spread.idxmax()]
        raise ValueError(f"GTFS stop {far.stop_name!r} is {spread.max():.0f} m from "
                         f"{far.station}")
    if not (table.lat.between(*BOUNDS["lat"]).all() and table.lon.between(*BOUNDS["lon"]).all()):
        raise ValueError("Station coordinates outside Toronto")

    order = {s: i for i, s in enumerate(dict.fromkeys(s for line in LINE_STATIONS.values()
                                                       for s in line))}
    table = table.loc[sorted(STATION_LINES, key=order.get)]
    return pd.DataFrame({
        "station": table.index,
        "lines": ["/".join(STATION_LINES[s]) for s in table.index],
        "lat": table.lat.round(6).to_numpy(), "lon": table.lon.round(6).to_numpy(),
        "gtfs_stops": table.gtfs_stops.astype(int).to_numpy(),
    })


def route_names(routes):
    """Mode, route (number or subway line code), and public name for each GTFS route."""
    routes = routes[routes.route_type.astype(int).isin(ROUTE_MODES)]
    mode = routes.route_type.astype(int).map(ROUTE_MODES)
    number = routes.route_short_name.astype(str).str.strip()
    route = number.where(mode != "subway", number.map(SUBWAY_LINES))
    name = routes.route_long_name.astype(str).str.strip()
    table = pd.DataFrame({"mode": mode, "route": route, "name": name}).dropna()
    return table.drop_duplicates(["mode", "route"]).sort_values(["mode", "route"],
                                                               key=_natural)


def _natural(column):
    """Sort route numbers numerically and line codes after them."""
    if column.name != "route":
        return column
    return column.map(lambda r: (0, int(r), "") if r.isdigit() else (1, 0, r))


def build(gtfs_zip):
    with zipfile.ZipFile(gtfs_zip) as archive:
        stops = pd.read_csv(io.BytesIO(archive.read("stops.txt")), dtype=str)
        routes = pd.read_csv(io.BytesIO(archive.read("routes.txt")), dtype=str)
    return stations(stops), route_names(routes)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gtfs", type=Path, default=GTFS_FILE, help="GTFS zip (downloaded "
                        "if missing)")
    parser.add_argument("--out-dir", type=Path, default=REFERENCE)
    parser.add_argument("--force", action="store_true", help="Download the GTFS feed again")
    args = parser.parse_args()
    gtfs = args.gtfs.resolve()
    if args.force or not gtfs.exists():
        obtain(gtfs, gtfs_url(), True, lambda content: zipfile.ZipFile(io.BytesIO(content)))
    station_table, name_table = build(gtfs)
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    station_table.to_csv(out / "stations.csv", index=False)
    name_table.to_csv(out / "route_names.csv", index=False)
    print(f"Wrote {len(station_table)} stations and {len(name_table)} route names to {out}")


if __name__ == "__main__":
    main()
