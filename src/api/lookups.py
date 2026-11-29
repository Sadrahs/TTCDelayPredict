"""Build the lookup tables the API serves alongside the trained models.

  base_rates     each active route's delay rate over the last 28 days of data, overall and by
                 hour of day. The deployed models need these; in production they are as old as
                 the latest monthly TTC data release.
  typical_weather  median temperature, wind, and visibility by month and hour, used when a
                 request leaves weather out
  hotspots       stations, routes, and causes with the most recorded delays, overall and per mode
  stations       every subway station with its lines, coordinates, and recorded delays per mode
                 (for the station picker and the hotspot map)

Route names and station coordinates come from data/reference/ (python -m src.data.reference).

Writes src/models/saved/api_lookups.json. Rerun after each data refresh; retraining is not needed.

Run from the repository root:  python -m src.api.lookups
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.clean import LINE_STATIONS, TZ
from src.data.reference import REFERENCE
from src.features.build_features import PROCESSED, RATE_WINDOW_DAYS
from src.models.evaluate import MODES
from src.models.train import SAVED

LOOKUPS_FILE = "api_lookups.json"
TOP_N = 50  # longest hotspot list the API can return
NUMERIC_WEATHER = ["temp_c", "wind_speed_kmh", "visibility_km"]


def base_rates(panel, names=None):
    """Delay rates over the final 28 days of the panel, for routes still active at its end.

    Matches the training features: `rate_28d` is the share of delayed hours, and
    `hour_rates[h]` is the share of delayed hours at local hour h. `names` is the route-name
    table; a route without a name for its own mode takes the name of the same number in another
    mode (a bus replacing a streetcar), else none.
    """
    named, by_number = {}, {}
    if names is not None:
        for row in names.itertuples():
            named[f"{row.mode}:{row.route}"] = row.name
            by_number.setdefault(str(row.route), row.name)
    end = panel.hour_utc.max()
    active = panel.groupby("route_key", observed=True).hour_utc.max() == end
    window = panel[panel.route_key.isin(active[active].index)
                   & (panel.hour_utc > end - pd.Timedelta(days=RATE_WINDOW_DAYS))]
    routes = {}
    for route_key, rows in window.groupby("route_key", observed=True):
        by_hour = rows.groupby("hour").delayed.mean().reindex(range(24))
        routes[str(route_key)] = {
            "mode": str(rows["mode"].iloc[0]),
            "route": str(route_key).split(":", 1)[1],
            "name": named.get(str(route_key), by_number.get(str(route_key).split(":", 1)[1])),
            "rate_28d": round(float(rows.delayed.mean()), 5),
            "hour_rates": [None if np.isnan(r) else round(float(r), 5) for r in by_hour],
        }
    as_of = end.tz_convert(TZ).date().isoformat()
    return {"as_of": as_of, "window_days": RATE_WINDOW_DAYS, "routes": routes}


def typical_weather(hourly):
    """Median reading by month and local hour: {feature: [[24 values] for each month]}."""
    local = hourly.hour_utc.dt.tz_convert(TZ)
    medians = hourly[NUMERIC_WEATHER].groupby([local.dt.month, local.dt.hour]).median()
    full = pd.MultiIndex.from_product([range(1, 13), range(24)])
    medians = medians.reindex(full).interpolate(limit_direction="both")
    return {f: medians[f].round(1).to_numpy().reshape(12, 24).tolist() for f in NUMERIC_WEATHER}


def _ranked(delays, key, extra=None, n=TOP_N):
    """Delay count, total minutes, and leading cause for each value of `key`, most delays first."""
    groups = delays.groupby(key, observed=True)
    table = groups.agg(delays=("min_delay", "size"), delay_minutes=("min_delay", "sum"),
                       median_minutes=("min_delay", "median"), **(extra or {}))
    table["top_cause"] = groups.cause.agg(lambda c: c.mode().iat[0] if c.notna().any() else None)
    table = table.sort_values(["delays", "delay_minutes"], ascending=False).head(n)
    return [{k: _plain(v) for k, v in row.items()}
            for row in table.reset_index().to_dict("records")]


def _plain(value):
    """JSON-friendly scalar."""
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return round(float(value), 4)
    return str(value)


def hotspots(delays):
    """Top stations, routes, and causes overall and per mode. Only incidents with a delay count."""
    delays = delays[delays.min_delay.fillna(0) > 0].assign(min_delay=lambda d: d.min_delay.astype(int))
    routes = delays[delays.route.notna()]
    routes = routes.assign(route=routes.route.str.split("/")).explode("route")  # YU/BD -> both
    routes = routes.assign(route_key=routes["mode"] + ":" + routes.route)
    result = {"period": {"start": delays.datetime_local.min().date().isoformat(),
                         "end": delays.datetime_local.max().date().isoformat()}}
    for mode in ["all", *MODES]:
        d = delays if mode == "all" else delays[delays["mode"] == mode]
        r = routes if mode == "all" else routes[routes["mode"] == mode]
        causes = d.groupby("cause").agg(delays=("min_delay", "size"),
                                        delay_minutes=("min_delay", "sum"),
                                        median_minutes=("min_delay", "median"))
        causes = causes.sort_values("delays", ascending=False).assign(
            share=lambda c: (c.delays / len(d)).round(4))
        result[mode] = {
            "total_delays": len(d),
            "total_delay_minutes": int(d.min_delay.sum()),
            "stations": _ranked(d[d.station.notna()], "station"),
            "routes": _ranked(r, "route_key", extra={"mode": ("mode", "first"),
                                                     "route": ("route", "first")}),
            "causes": [{k: _plain(v) for k, v in row.items()}
                       for row in causes.reset_index().to_dict("records")],
        }
    return result


def station_delays(delays, reference):
    """Each reference station with its lines, coordinates, and delay totals per mode.

    {"stations": [{station, lines, lat, lon}], "lines": {line: [stations in track order]},
    "delays": {mode: {station: {delays, delay_minutes, median_minutes, top_cause}}}}. Stations
    with no delays for a mode are left out of that mode's table.
    """
    delays = delays[(delays.min_delay.fillna(0) > 0) & delays.station.notna()]
    delays = delays.assign(min_delay=delays.min_delay.astype(int))
    known = set(reference.station)
    unknown = set(delays.station) - known
    if unknown:
        raise ValueError(f"Stations missing from the reference table: {sorted(unknown)}")
    stations = [{"station": r.station, "lines": r.lines.split("/"), "lat": float(r.lat),
                 "lon": float(r.lon)} for r in reference.itertuples()]
    tables = {}
    for mode in ["all", *MODES]:
        d = delays if mode == "all" else delays[delays["mode"] == mode]
        ranked = _ranked(d, "station", n=len(known))
        tables[mode] = {row.pop("station"): row for row in ranked}
    lines = {line: [s for s in order if s in known] for line, order in LINE_STATIONS.items()}
    return {"stations": stations, "lines": lines, "delays": tables}


def load_reference(folder=REFERENCE):
    """The station and route-name tables, or (None, None) when they have not been built."""
    folder = Path(folder)
    if not (folder / "stations.csv").exists():
        return None, None
    return (pd.read_csv(folder / "stations.csv"),
            pd.read_csv(folder / "route_names.csv", dtype=str))


def build(panel, hourly, delays, stations=None, names=None):
    lookups = {"base_rates": base_rates(panel, names), "typical_weather": typical_weather(hourly),
               "hotspots": hotspots(delays)}
    if stations is not None:
        lookups["stations"] = station_delays(delays, stations)
    return lookups


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED)
    parser.add_argument("--reference-dir", type=Path, default=REFERENCE)
    parser.add_argument("--out-dir", type=Path, default=SAVED)
    args = parser.parse_args()
    folder = args.processed_dir.resolve()
    panel = pd.read_parquet(folder / "features_hourly.parquet",
                            columns=["route_key", "mode", "hour_utc", "hour", "delayed"])
    hourly = pd.read_parquet(folder / "weather_hourly.parquet")
    delays = pd.read_parquet(folder / "delays.parquet",
                             columns=["mode", "route", "station", "cause", "min_delay",
                                      "datetime_local"])
    stations, names = load_reference(args.reference_dir)
    if stations is None:
        parser.error(f"No reference tables in {args.reference_dir}; run python -m "
                     "src.data.reference first")
    lookups = build(panel, hourly, delays, stations, names)
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / LOOKUPS_FILE).write_text(json.dumps(lookups, indent=1) + "\n")
    rates = lookups["base_rates"]
    print(f"Wrote {out / LOOKUPS_FILE}: base rates for {len(rates['routes'])} routes as of "
          f"{rates['as_of']}, hotspots for {lookups['hotspots']['period']}")


if __name__ == "__main__":
    main()
