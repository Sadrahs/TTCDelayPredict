"""Build model-ready features from the cleaned delay log.

The delay log only records incidents, so "no delay" examples have to be constructed.
The unit of prediction is one route (or subway line) during one clock hour:

  features_hourly.parquet     one row per route-hour while the route is active.
                              Task A target: `delayed` (any incident with min_delay > 0).
  features_incidents.parquet  one row per delay incident, with the features of its route-hour.
                              Task B target: `min_delay`.
  feature_report.json         row counts, positive rates, and the feature groups.

Every feature describes the hour itself (calendar, weather) or uses only earlier hours
(lags), so nothing from the hour being predicted leaks into its features.

Run from the repository root:  python -m src.features.build_features
"""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.clean import RAW, TZ, load_daily_weather

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"

MIN_ROUTE_DELAYS = 100  # routes with fewer delays in 2022-2024 are too sparse to model
EDGE_DAYS = 30          # a route first seen this close to the data start is treated as active
RATE_WINDOW_DAYS = 28   # window for historical delay rates
RUSH_HOURS = {6, 7, 8, 15, 16, 17, 18}  # TTC peak periods: 6-9 a.m. and 3-7 p.m.

# Feature groups, so modeling can include or drop each group explicitly.
CALENDAR = ["hour", "day_of_week", "month", "is_weekend", "is_holiday", "is_rush_hour"]
WEATHER = ["temp_c", "wind_speed_kmh", "visibility_km", "is_rain", "is_snow", "is_freezing",
           "is_extreme_cold", "day_rain_mm", "day_snow_cm", "prev_day_snow_cm"]
ROUTE = ["mode", "route_key"]
# Delay rates over the previous 4 weeks. Need data refreshed about monthly at prediction time.
BASE_RATES = ["route_rate_28d", "route_hour_rate_28d"]
# Delays in the last few hours. Need a live incident feed at prediction time.
RECENT_LAGS = ["route_delays_prev_1h", "route_delays_prev_3h", "route_delays_prev_24h",
               "mode_delays_prev_1h", "mode_delays_prev_3h"]
FEATURES = CALENDAR + WEATHER + ROUTE + BASE_RATES + RECENT_LAGS


# --- Calendar ---------------------------------------------------------------------------

def easter(year):
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day + 1)


def nth_monday(year, month, n):
    first = date(year, month, 1)
    return first + timedelta(days=(7 - first.weekday()) % 7 + 7 * (n - 1))


def ontario_holidays(year):
    """Ontario public holidays plus Civic Holiday (the TTC runs holiday service on all of them).

    Holidays falling on a weekend also mark the weekday they are observed on.
    """
    days = {
        date(year, 1, 1), nth_monday(year, 2, 3), easter(year) - timedelta(days=2),
        date(year, 5, 24) - timedelta(days=date(year, 5, 24).weekday()),  # Victoria Day
        date(year, 7, 1), nth_monday(year, 8, 1), nth_monday(year, 9, 1),
        nth_monday(year, 10, 2), date(year, 12, 25), date(year, 12, 26),
    }
    for fixed in (date(year, 1, 1), date(year, 7, 1)):
        if fixed.weekday() >= 5:
            days.add(fixed + timedelta(days=7 - fixed.weekday()))  # following Monday
    # Christmas and Boxing Day both need weekdays: Sat/Sun -> Mon/Tue, Sun/Mon -> Mon/Tue.
    if date(year, 12, 25).weekday() >= 5:
        days.update({date(year, 12, 27), date(year, 12, 28)})
    elif date(year, 12, 26).weekday() == 5:
        days.add(date(year, 12, 28))
    return days


def calendar_features(local_times):
    """Calendar features for tz-aware Toronto timestamps (also used by the API)."""
    local_times = pd.Series(local_times)
    years = local_times.dt.year.unique()
    holidays = set().union(*(ontario_holidays(int(y)) for y in years))
    dow = local_times.dt.day_of_week
    is_weekend = dow >= 5
    is_holiday = local_times.dt.date.isin(holidays)
    hour = local_times.dt.hour
    return pd.DataFrame({
        "hour": hour.astype("int8"),
        "day_of_week": dow.astype("int8"),
        "month": local_times.dt.month.astype("int8"),
        "is_weekend": is_weekend.astype("int8"),
        "is_holiday": is_holiday.astype("int8"),
        "is_rush_hour": (hour.isin(RUSH_HOURS) & ~is_weekend & ~is_holiday).astype("int8"),
    }, index=local_times.index)


# --- Route-hour panel ---------------------------------------------------------------------

def route_incidents(delays):
    """Incidents keyed by route and UTC hour. Subway YU/BD incidents count for both lines."""
    frame = delays.loc[delays.route.notna(), ["mode", "route", "datetime_local", "min_delay"]]
    frame = frame.assign(route=frame.route.str.split("/")).explode("route", ignore_index=True)
    return frame.assign(
        route_key=frame["mode"] + ":" + frame.route,
        hour_utc=frame.datetime_local.dt.tz_convert("UTC").dt.floor("h"),
        is_delay=frame.min_delay.fillna(0) > 0,
    )


def active_routes(incidents, start, end, min_delays=MIN_ROUTE_DELAYS):
    """Routes with enough delays, and the hours each was active (first to last delay).

    Routes first or last seen within EDGE_DAYS of the data boundaries are treated as active
    for the whole period; otherwise the window starts/ends at the day of the first/last delay.
    """
    delays = incidents[incidents.is_delay]
    spans = delays.groupby("route_key").agg(mode=("mode", "first"), n=("is_delay", "size"),
                                            first=("hour_utc", "min"), last=("hour_utc", "max"))
    spans = spans[spans.n >= min_delays]
    edge = pd.Timedelta(days=EDGE_DAYS)
    first_day = spans["first"].dt.tz_convert(TZ).dt.floor("D", ambiguous=True,
                                                          nonexistent="shift_forward")
    last_day = spans["last"].dt.tz_convert(TZ).dt.floor("D", ambiguous=True,
                                                        nonexistent="shift_forward")
    spans["start"] = first_day.dt.tz_convert("UTC").where(spans["first"] > start + edge, start)
    spans["end"] = (last_day + pd.Timedelta(days=1)).dt.tz_convert("UTC").where(
        spans["last"] < end - edge, end)
    return spans.reset_index()[["route_key", "mode", "n", "start", "end"]]


def build_panel(incidents, routes):
    """One row per active route-hour with incident counts for that hour."""
    pieces = [pd.DataFrame({"route_key": r.route_key, "mode": r.mode,
                            "hour_utc": pd.date_range(r.start, r.end, freq="h", inclusive="left")})
              for r in routes.itertuples()]
    panel = pd.concat(pieces, ignore_index=True)
    counts = (incidents.assign(delay_minutes=incidents.min_delay.fillna(0))
              .groupby(["route_key", "hour_utc"])
              .agg(n_incidents=("is_delay", "size"), n_delays=("is_delay", "sum"),
                   delay_minutes=("delay_minutes", "sum"))
              .reset_index())
    panel = panel.merge(counts, on=["route_key", "hour_utc"], how="left", validate="one_to_one")
    for col in ("n_incidents", "n_delays", "delay_minutes"):
        panel[col] = panel[col].fillna(0).astype("int32")
    panel["delayed"] = (panel.n_delays > 0).astype("int8")
    return panel.sort_values(["route_key", "hour_utc"], ignore_index=True)


# --- Lags (past hours only) ---------------------------------------------------------------

def add_lag_features(panel, incidents):
    """Recent delay counts and historical delay rates, from hours strictly before each row.

    The panel is one contiguous hourly series per route, so shifting and rolling by rows
    is the same as by time.
    """
    gaps = panel.groupby("route_key").hour_utc.diff().dropna()
    if (gaps != pd.Timedelta(hours=1)).any():
        raise ValueError("Panel hours must be contiguous within each route")

    by_route = panel.groupby("route_key", sort=False)
    past = by_route.n_delays.shift(1)  # delays in the previous hour; NaN for a route's first hour
    panel["route_delays_prev_1h"] = past
    for hours in (3, 24):
        panel[f"route_delays_prev_{hours}h"] = (
            past.groupby(panel.route_key).rolling(hours, min_periods=1).sum()
            .reset_index(level=0, drop=True))

    window = 24 * RATE_WINDOW_DAYS
    past_delayed = by_route.delayed.shift(1)
    panel["route_rate_28d"] = (
        past_delayed.groupby(panel.route_key).rolling(window, min_periods=24 * 7).mean()
        .reset_index(level=0, drop=True))
    # Same local hour of day on previous days (e.g. the last 28 weekday-or-weekend 8 a.m.s).
    keys = [panel.route_key, panel.hour]
    same_hour_past = panel.groupby(keys).delayed.shift(1)
    panel["route_hour_rate_28d"] = (
        same_hour_past.groupby(keys).rolling(RATE_WINDOW_DAYS, min_periods=7).mean()
        .reset_index(level=[0, 1], drop=True))

    # Network-wide delays per mode, from every route (including sparse ones not in the panel).
    mode_counts = (incidents[incidents.is_delay].groupby(["mode", "hour_utc"]).size()
                   .rename("n").reset_index())
    hours = pd.date_range(panel.hour_utc.min(), panel.hour_utc.max(), freq="h")
    grid = pd.MultiIndex.from_product([sorted(panel["mode"].unique()), hours],
                                      names=["mode", "hour_utc"])
    mode_series = (mode_counts.set_index(["mode", "hour_utc"]).n.reindex(grid, fill_value=0)
                   .reset_index())
    mode_past = mode_series.groupby("mode").n.shift(1)
    mode_series["mode_delays_prev_1h"] = mode_past
    mode_series["mode_delays_prev_3h"] = (
        mode_past.groupby(mode_series["mode"]).rolling(3, min_periods=1).sum()
        .reset_index(level=0, drop=True))
    return panel.merge(mode_series.drop(columns="n"), on=["mode", "hour_utc"], how="left",
                       validate="many_to_one")


# --- Weather ------------------------------------------------------------------------------

def weather_features(hourly, daily):
    """Hourly weather keyed by UTC hour, with that local day's and the previous day's totals.

    A panel hour [h, h+1) uses the observation at h. Short gaps (up to 3 hours) in the
    numeric readings are interpolated; condition flags without a report count as absent.
    """
    w = hourly.sort_values("hour_utc").set_index("hour_utc")
    numeric = w[["temp_c", "wind_speed_kmh", "visibility_km"]].interpolate(
        limit=3, limit_area="inside")
    flags = w[["is_rain", "is_snow", "is_freezing"]].fillna(False).astype("int8")
    out = pd.concat([numeric, flags], axis=1).reset_index()
    out["is_extreme_cold"] = (out.temp_c <= -15).astype("int8")  # EDA: 30-50% more delays

    daily = daily.sort_values("date_local")
    daily = daily.assign(prev_day_snow_cm=daily.day_snow_cm.shift(1))
    out["date_local"] = out.hour_utc.dt.tz_convert(TZ).dt.date
    # Snow on ground is left out: Pearson leaves it blank on ~30% of winter days.
    out = out.merge(daily[["date_local", "day_rain_mm", "day_snow_cm", "prev_day_snow_cm"]],
                    on="date_local", how="left", validate="many_to_one")
    return out.drop(columns="date_local")


# --- Assemble -----------------------------------------------------------------------------

def build(delays, hourly, daily, min_route_delays=MIN_ROUTE_DELAYS):
    incidents = route_incidents(delays)
    start = hourly.hour_utc.min()
    end = hourly.hour_utc.max() + pd.Timedelta(hours=1)
    routes = active_routes(incidents, start, end, min_route_delays)

    panel = build_panel(incidents, routes)
    panel["datetime_local"] = panel.hour_utc.dt.tz_convert(TZ)
    panel = pd.concat([panel, calendar_features(panel.datetime_local)], axis=1)
    panel = add_lag_features(panel, incidents)
    panel = panel.merge(weather_features(hourly, daily), on="hour_utc", how="left",
                        validate="many_to_one")
    panel["route"] = panel.route_key.str.split(":").str[1]
    for col in ("mode", "route_key", "route"):
        panel[col] = panel[col].astype("category")
    float_cols = panel.select_dtypes("float64").columns
    panel[float_cols] = panel[float_cols].astype("float32")

    id_cols = ["route_key", "mode", "route", "hour_utc", "datetime_local"]
    targets = ["delayed", "n_delays", "n_incidents", "delay_minutes"]
    panel = panel[id_cols + targets + [f for f in FEATURES if f not in id_cols]]

    # Task B: each delay incident gets the features of its route-hour.
    delay_rows = incidents.loc[incidents.is_delay, ["route_key", "hour_utc", "datetime_local",
                                                    "min_delay"]]
    feature_cols = ["route_key", "hour_utc"] + [f for f in FEATURES if f != "route_key"]
    incident_table = delay_rows.merge(panel[feature_cols], on=["route_key", "hour_utc"],
                                      how="inner", validate="many_to_one")
    incident_table = incident_table.sort_values(["datetime_local", "route_key"], ignore_index=True)
    incident_table["min_delay"] = incident_table.min_delay.astype("int32")
    return panel, incident_table, report(panel, incident_table, incidents, routes)


def report(panel, incident_table, incidents, routes):
    delays = incidents[incidents.is_delay]
    modeled = delays.route_key.isin(routes.route_key)
    by_mode = panel.groupby("mode", observed=True).agg(
        routes=("route_key", "nunique"), route_hours=("delayed", "size"),
        positive_rate=("delayed", "mean"))
    return {
        "min_route_delays": MIN_ROUTE_DELAYS,
        "route_hours": len(panel),
        "positive_rate": round(float(panel.delayed.mean()), 4),
        "delays_on_modeled_routes": round(float(modeled.mean()), 4),
        "by_mode": {m: {"routes": int(r.routes), "route_hours": int(r.route_hours),
                        "positive_rate": round(float(r.positive_rate), 4)}
                    for m, r in by_mode.iterrows()},
        "incident_rows": len(incident_table),
        "missing_share": {f: round(float(panel[f].isna().mean()), 4)
                          for f in FEATURES if panel[f].isna().any()},
        "feature_groups": {"calendar": CALENDAR, "weather": WEATHER, "route": ROUTE,
                           "base_rates": BASE_RATES, "recent_lags": RECENT_LAGS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED)
    parser.add_argument("--raw-dir", type=Path, default=RAW)
    args = parser.parse_args()
    folder = args.processed_dir.resolve()
    delays = pd.read_parquet(folder / "delays.parquet")
    hourly = pd.read_parquet(folder / "weather_hourly.parquet")
    daily = load_daily_weather(args.raw_dir.resolve())
    panel, incident_table, summary = build(delays, hourly, daily)
    panel.to_parquet(folder / "features_hourly.parquet", index=False)
    incident_table.to_parquet(folder / "features_incidents.parquet", index=False)
    (folder / "feature_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {len(panel):,} route-hours and {len(incident_table):,} delay incidents to {folder}")


if __name__ == "__main__":
    main()
