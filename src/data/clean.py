"""Clean TTC delay logs, standardize them across modes, and merge Pearson weather.

Reads data/raw/ (from download.py) and writes:
  data/processed/delays.parquet          one row per incident, all modes, with weather
  data/processed/weather_hourly.parquet  cleaned hourly weather (UTC hours, no gaps)
  data/processed/cleaning_report.json    row counts and data-quality notes
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TZ = "America/Toronto"
MODES = ("subway", "bus", "streetcar")

# Subway stations in service 2022-2024, by line code used in the TTC logs.
LINE_STATIONS = {
    "YU": ["VAUGHAN MC", "HIGHWAY 407", "PIONEER VILLAGE", "YORK UNIVERSITY", "FINCH WEST",
           "DOWNSVIEW PARK", "SHEPPARD WEST", "WILSON", "YORKDALE", "LAWRENCE WEST", "GLENCAIRN",
           "EGLINTON WEST", "ST CLAIR WEST", "DUPONT", "SPADINA", "ST GEORGE", "MUSEUM",
           "QUEEN'S PARK", "ST PATRICK", "OSGOODE", "ST ANDREW", "UNION", "KING", "QUEEN", "DUNDAS",
           "COLLEGE", "WELLESLEY", "BLOOR-YONGE", "ROSEDALE", "SUMMERHILL", "ST CLAIR",
           "DAVISVILLE", "EGLINTON", "LAWRENCE", "YORK MILLS", "SHEPPARD-YONGE",
           "NORTH YORK CENTRE", "FINCH"],
    "BD": ["KIPLING", "ISLINGTON", "ROYAL YORK", "OLD MILL", "JANE", "RUNNYMEDE", "HIGH PARK",
           "KEELE", "DUNDAS WEST", "LANSDOWNE", "DUFFERIN", "OSSINGTON", "CHRISTIE", "BATHURST",
           "SPADINA", "ST GEORGE", "BAY", "BLOOR-YONGE", "SHERBOURNE", "CASTLE FRANK", "BROADVIEW",
           "CHESTER", "PAPE", "DONLANDS", "GREENWOOD", "COXWELL", "WOODBINE", "MAIN STREET",
           "VICTORIA PARK", "WARDEN", "KENNEDY"],
    "SHP": ["SHEPPARD-YONGE", "BAYVIEW", "BESSARION", "LESLIE", "DON MILLS"],
    "SRT": ["KENNEDY", "LAWRENCE EAST", "ELLESMERE", "MIDLAND", "SCARBOROUGH CENTRE", "MCCOWAN"],
}
# Logged spellings that differ from the canonical name (matched after normalize()).
STATION_ALIASES = {
    "BLOOR": "BLOOR-YONGE", "YONGE": "BLOOR-YONGE", "YONGE AND BLOOR": "BLOOR-YONGE",
    "BLOOR AND YONGE": "BLOOR-YONGE", "SHEPPARD": "SHEPPARD-YONGE", "SHEPPARD YONGE": "SHEPPARD-YONGE",
    "NORTH YORK CTR": "NORTH YORK CENTRE", "SCARBOROUGH CTR": "SCARBOROUGH CENTRE",
    "SCARBOROUGH CEN": "SCARBOROUGH CENTRE", "MAIN": "MAIN STREET", "VAUGHAN": "VAUGHAN MC",
    "VAUGHAN METROPOLITAN CENTRE": "VAUGHAN MC", "DOWNSVIEW": "DOWNSVIEW PARK",
    "SHEPPARD AND YONGE": "SHEPPARD-YONGE", "SCARBOROUGH CENTER": "SCARBOROUGH CENTRE",
    "SCARBOROUGH TOWN": "SCARBOROUGH CENTRE", "SCARBOROUGH TOWN CENTRE": "SCARBOROUGH CENTRE",
    "LAWRENCE RT": "LAWRENCE EAST", "ELLESMERE RT": "ELLESMERE", "MIDLAND RT": "MIDLAND",
    "MCCOWAN RT": "MCCOWAN", "KENNEDY RT": "KENNEDY",
    # Frequent misspellings in bus/streetcar logs.
    "CASTLEFRANK": "CASTLE FRANK", "PIONNER VILLAGE": "PIONEER VILLAGE",
    "PIONEER VILAGE": "PIONEER VILLAGE", "YORKMILLS": "YORK MILLS", "YORK MILL": "YORK MILLS",
    "OLD MILLS": "OLD MILL", "EGLINOTN WEST": "EGLINTON WEST", "EGLINGTON WEST": "EGLINTON WEST",
    "EGLINOTN": "EGLINTON", "EGLINGTON": "EGLINTON", "ISLINTON": "ISLINGTON",
    "DONMILLS": "DON MILLS", "KENENDY": "KENNEDY",
}
STATION_LINES = {}
for _line, _stations in LINE_STATIONS.items():
    for _station in _stations:
        STATION_LINES.setdefault(_station, []).append(_line)

# Shared cause categories across modes. Bus/streetcar incidents map directly.
INCIDENT_CAUSES = {
    "MECHANICAL": "Mechanical",
    "OPERATIONS": "Operations", "OPERATIONS - OPERATOR": "Operations",
    "LATE ENTERING SERVICE": "Operations", "UTILIZED OFF ROUTE": "Operations",
    "SECURITY": "Security",
    "COLLISION - TTC": "Collision", "COLLISION - TTC INVOLVED": "Collision",
    "ROAD BLOCKED - NON-TTC COLLISION": "Collision",
    "DIVERSION": "Diversion",
    "EMERGENCY SERVICES": "Emergency services",
    "CLEANING - UNSANITARY": "Cleaning", "CLEANING - DISINFECTION": "Cleaning",
    "INVESTIGATION": "Investigation / held", "HELD BY": "Investigation / held",
    "RAIL/SWITCHES": "Infrastructure", "OVERHEAD": "Infrastructure",
    "GENERAL DELAY": "General / other", "VISION": "General / other",
}
# Subway codes: first letter is the responsible department, refined by description keywords.
CODE_PREFIX_CAUSES = {"E": "Mechanical", "P": "Infrastructure", "S": "Security",
                      "T": "Operations", "M": "General / other"}
DESCRIPTION_CAUSES = (
    (r"INJURED OR ILL CUSTOMER|PASSENGER ASSISTANCE ALARM|PRIORITY ONE", "Passenger / medical"),
    (r"UNSANITARY", "Cleaning"),
    (r"WEATHER|STORM", "Weather"),
    (r"FIRE/SMOKE", "Emergency services"),
)


def normalize(text):
    """Uppercase, unify separators, and drop punctuation so spellings compare equal."""
    if pd.isna(text):
        return pd.NA
    text = str(text).upper().replace("&", " AND ").replace("/", " AND ")
    text = re.sub(r"[^A-Z0-9 ]+", " ", text.replace("'", ""))
    text = re.sub(r"\bAT\b", "AND", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text or pd.NA


_STATION_SUFFIX = re.compile(r"\s+(STN|S|ST|STA|STAT|STATI|STATIO|STATION)$")
_LINE_QUALIFIER = re.compile(r"\s+(BD|YU|YUS|SRT|SHP)$")
_STATION_KEYS = {normalize(name): name for name in STATION_LINES}
_STATION_KEYS.update({normalize(alias): name for alias, name in STATION_ALIASES.items()})


def normalize_location(text):
    """Normalized text with truncated station suffixes ("PIONEER VILLAGE STATIO") repaired."""
    text = normalize(text)
    if pd.isna(text):
        return text
    if re.search(r"\s(STN|STA|STAT|STATI|STATIO)$", text):
        text = _STATION_SUFFIX.sub(" STATION", text)
    return text


def canonical_station(text, require_suffix=False):
    """Map a logged location to a canonical subway station, or NA.

    Subway logs often name a segment ("UNION STATION TO KING"); the first station is used.
    For bus/streetcar locations, require_suffix avoids matching streets ("QUEEN AND ...").
    """
    if pd.isna(text):
        return pd.NA
    text = normalize(re.sub(r"\s*\(.*$", "", str(text)))  # "UNION STATION (TO KING"
    if pd.isna(text):
        return pd.NA
    text = re.split(r"\s+(?:TO|TOWARDS)(?:\s|$)", text)[0]
    has_suffix = bool(_STATION_SUFFIX.search(text))
    text = _STATION_SUFFIX.sub("", text)
    text = _LINE_QUALIFIER.sub("", text)
    text = _STATION_SUFFIX.sub("", text)  # qualifier before suffix: "KENNEDY STATION SRT"
    if require_suffix and not has_suffix:
        return pd.NA
    return _STATION_KEYS.get(text, pd.NA)


def clean_subway_line(text):
    text = normalize(text)
    if pd.isna(text):
        return pd.NA
    tokens = set(text.split())
    yonge = bool(tokens & {"YU", "YUS", "Y", "YONGE"})
    bloor = bool(tokens & {"BD", "B", "BLOOR"}) or "LINE 2" in text
    if yonge and bloor:
        return "YU/BD"
    if yonge or text in ("LINE 1",):
        return "YU"
    if bloor:
        return "BD"
    if tokens & {"SHP", "SHEPPARD"} or text == "LINE 4":
        return "SHP"
    if tokens & {"SRT", "RT"} or text == "LINE 3":
        return "SRT"
    return pd.NA


def clean_route(text):
    """Bus/streetcar route number ("927 HIGHWAY 27" -> "927"); non-route entries become NA."""
    match = re.match(r"^\s*(\d{1,3})(?:\.0)?\b", str(text)) if pd.notna(text) else None
    return match.group(1) if match else pd.NA


def clean_direction(series):
    return series.str.strip().str.upper().where(lambda s: s.isin(["N", "S", "E", "W", "B"]))


def load_code_descriptions(raw=RAW):
    folder = raw / "ttc" / "subway" / "codes"
    sheet = pd.read_excel(folder / "ttc-subway-delay-codes.xlsx", header=None, dtype=str)
    pairs = [sheet.iloc[:, [i, i + 1]].set_axis(["code", "description"], axis=1)
             for i in range(sheet.shape[1] - 1)]
    older = pd.concat(pairs).dropna()
    older = older[older.code.str.fullmatch(r"\s*[A-Z][A-Z0-9]{1,5}\s*")]
    newer = pd.read_csv(folder / "code-descriptions.csv", dtype=str, encoding="utf-8")
    newer = newer.rename(columns={"CODE": "code", "DESCRIPTION": "description"})
    codes = pd.concat([older, newer[["code", "description"]]])  # older first: keeps its casing
    codes["code"] = codes.code.str.strip()
    # The 2025 file has mojibake dashes ("â"); restore them.
    codes["description"] = (codes.description.str.replace("â\u0080\u0093", "-")
                            .str.replace("â", "-").str.strip())
    return dict(codes.drop_duplicates("code").itertuples(index=False, name=None))


def subway_cause(code, description):
    text = "" if pd.isna(description) else description.upper()
    for pattern, cause in DESCRIPTION_CAUSES:
        if re.search(pattern, text):
            return cause
    return CODE_PREFIX_CAUSES.get(str(code)[:1], "General / other")


def localize(dates, times):
    """TTC logs record Toronto wall-clock time; resolve DST gaps/overlaps deterministically."""
    naive = pd.to_datetime(dates.str[:10] + " " + times, format="%Y-%m-%d %H:%M")
    return naive.dt.tz_localize(TZ, ambiguous=pd.Series(True, index=naive.index).to_numpy(),
                                nonexistent=pd.Timedelta(hours=1))


def read_mode(mode, raw=RAW):
    files = sorted((raw / "ttc" / mode / "csv").glob(f"ttc-{mode}-delay-data-*.csv"))
    if not files:
        raise FileNotFoundError(f"No {mode} CSVs in {raw}; run src/data/download.py first")
    return pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, na_values=[""])
                      for f in files], ignore_index=True)


def clean_mode(mode, frame, code_descriptions):
    """Return one mode's incidents in the shared schema."""
    if mode == "subway":
        location = frame["Station"]
        station = location.map(canonical_station)
        route = frame["Line"].map(clean_subway_line)
        # Fill a missing line only when the station serves exactly one line.
        single = station.map(lambda s: STATION_LINES[s][0]
                             if pd.notna(s) and len(STATION_LINES[s]) == 1 else pd.NA)
        route = route.fillna(single)
        code = frame["Code"].str.strip()
        incident = code.map(code_descriptions)
        cause = [subway_cause(c, d) for c, d in zip(code, incident)]
        direction = frame["Bound"]
    else:
        location = frame["Location"]
        station = location.map(lambda s: canonical_station(s, require_suffix=True))
        route = frame["Route" if mode == "bus" else "Line"].map(clean_route)
        code = pd.Series(pd.NA, index=frame.index)
        incident = frame["Incident"].str.strip()
        cause = incident.str.upper().map(INCIDENT_CAUSES).fillna("General / other")
        direction = frame["Direction" if mode == "bus" else "Bound"]

    vehicle = frame["Vehicle"].str.strip().replace({"0": pd.NA})
    return pd.DataFrame({
        "mode": mode,
        "datetime_local": localize(frame["Date"], frame["Time"]),
        "route": route.astype("string"),
        "route_raw": frame["Line" if mode != "bus" else "Route"].astype("string"),
        "location": location.map(normalize_location).astype("string"),
        "station": station.astype("string"),
        "direction": clean_direction(direction.astype("string")),
        "incident_code": code.astype("string"),
        "incident": incident.astype("string"),
        "cause": pd.Series(cause, index=frame.index, dtype="string"),
        "min_delay": pd.to_numeric(frame["Min Delay"]).astype("Int64"),
        "min_gap": pd.to_numeric(frame["Min Gap"]).astype("Int64"),
        "vehicle": vehicle.astype("string"),
    })


WEATHER_FLAGS = {
    "is_rain": r"RAIN|DRIZZLE|THUNDERSTORM",
    "is_snow": r"SNOW|ICE PELLETS",
    "is_freezing": r"FREEZING",
    "is_fog": r"FOG|HAZE|MIST",
    "is_thunder": r"THUNDER",
}


def load_hourly_weather(raw=RAW, station_id=51459):
    files = sorted((raw / "weather").glob(f"hourly-{station_id}-*.csv"))
    w = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in files], ignore_index=True)
    # ECCC LST is fixed UTC-05:00 year-round.
    utc = (pd.to_datetime(w["Date/Time (LST)"]) + pd.Timedelta(hours=5)).dt.tz_localize("UTC")
    out = pd.DataFrame({
        "hour_utc": utc,
        "temp_c": w["Temp (°C)"], "dew_point_c": w["Dew Point Temp (°C)"],
        "rel_humidity": w["Rel Hum (%)"], "wind_speed_kmh": w["Wind Spd (km/h)"],
        "visibility_km": w["Visibility (km)"], "pressure_kpa": w["Stn Press (kPa)"],
        "humidex": w["Hmdx"], "wind_chill": w["Wind Chill"],
        "weather_desc": w["Weather"].astype("string"),
    }).sort_values("hour_utc", ignore_index=True)
    if out.hour_utc.duplicated().any():
        raise ValueError("Duplicate weather hours")
    # Conditions are fully reported every 3 hours and otherwise only when notable;
    # carry the last report forward up to 2 hours (past observations only).
    out["weather_desc"] = out.weather_desc.ffill(limit=2)
    upper = out.weather_desc.str.upper()
    for flag, pattern in WEATHER_FLAGS.items():
        out[flag] = upper.str.contains(pattern, regex=True).astype("boolean")
    return out


def load_daily_weather(raw=RAW, station_id=51459):
    files = sorted((raw / "weather").glob(f"daily-{station_id}-*.csv"))
    d = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in files], ignore_index=True)
    return pd.DataFrame({
        "date_local": pd.to_datetime(d["Date/Time"]).dt.date,
        "day_max_temp_c": d["Max Temp (°C)"], "day_min_temp_c": d["Min Temp (°C)"],
        "day_rain_mm": d["Total Rain (mm)"], "day_snow_cm": d["Total Snow (cm)"],
        "day_precip_mm": d["Total Precip (mm)"], "snow_on_ground_cm": d["Snow on Grnd (cm)"],
    })


def merge_weather(delays, hourly, daily):
    """Attach the nearest hourly observation and that local date's daily totals."""
    utc = delays.datetime_local.dt.tz_convert("UTC")
    delays = delays.assign(hour_utc=(utc + pd.Timedelta(minutes=30)).dt.floor("h"),
                           date_local=delays.datetime_local.dt.date)
    merged = delays.merge(hourly, on="hour_utc", how="left", validate="many_to_one")
    merged = merged.merge(daily, on="date_local", how="left", validate="many_to_one")
    return merged.drop(columns=["hour_utc", "date_local"])


def build(raw=RAW):
    codes = load_code_descriptions(raw)
    report = {"modes": {}}
    frames = []
    for mode in MODES:
        frame = read_mode(mode, raw)
        n_raw = len(frame)
        frame = frame.drop_duplicates(ignore_index=True)
        cleaned = clean_mode(mode, frame, codes)
        frames.append(cleaned)
        report["modes"][mode] = {
            "raw_rows": n_raw,
            "exact_duplicates_dropped": n_raw - len(frame),
            "rows": len(cleaned),
            "raw_locations": int(frame.iloc[:, frame.columns.get_loc(
                "Station" if mode == "subway" else "Location")].nunique()),
            "normalized_locations": int(cleaned.location.nunique()),
            "rows_matched_to_subway_station": round(float(cleaned.station.notna().mean()), 4),
            "rows_missing_route": int(cleaned.route.isna().sum()),
            "rows_missing_direction": int(cleaned.direction.isna().sum()),
            "zero_minute_delay_share": round(float((cleaned.min_delay == 0).mean()), 4),
        }
        if mode == "subway":
            report["modes"][mode]["unknown_codes"] = (
                cleaned.loc[cleaned.incident.isna(), "incident_code"].value_counts().to_dict())

    delays = pd.concat(frames, ignore_index=True)
    hourly, daily = load_hourly_weather(raw), load_daily_weather(raw)
    delays = merge_weather(delays, hourly, daily)
    delays = delays.sort_values(["datetime_local", "mode"], ignore_index=True)
    report["total_rows"] = len(delays)
    report["rows_without_hourly_weather"] = int(delays.temp_c.isna().sum())
    report["hours_with_weather_desc"] = round(float(hourly.weather_desc.notna().mean()), 4)
    return delays, hourly, report


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=RAW)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED)
    args = parser.parse_args()
    delays, hourly, report = build(args.raw_dir.resolve())
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    delays.to_parquet(out / "delays.parquet", index=False)
    hourly.to_parquet(out / "weather_hourly.parquet", index=False)
    (out / "cleaning_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Wrote {len(delays):,} incidents to {out / 'delays.parquet'}")


if __name__ == "__main__":
    main()
