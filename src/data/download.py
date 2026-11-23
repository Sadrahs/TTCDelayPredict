"""Download annual TTC archives, subway code lookups, and matching ECCC weather.

Requires Python 3.10+, curl, and the packages in requirements.txt.
Raw source values are preserved; cleaning and timezone conversion happen later.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

from openpyxl import load_workbook

CKAN = "https://ckan0.cf.opendata.inter.prod-toronto.ca/api/3/action/package_show"
WEATHER = "https://climate.weather.gc.ca/climate_data/bulk_data_e.html"
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw"
# Subway incident codes: the 2022 workbook includes SRT codes; the 2025 CSV adds newer codes.
CODE_LOOKUPS = (("ttc-subway-delay-codes", "XLSX", "ttc-subway-delay-codes.xlsx"),
                ("Code Descriptions.csv", "CSV", "code-descriptions.csv"))


def fetch(url):
    """curl handles system TLS certificates, bounded timeouts and retries."""
    return subprocess.run(
        ["curl", "--fail", "--silent", "--show-error", "--location",
         "--retry", "3", "--retry-delay", "2", "--connect-timeout", "20",
         "--max-time", "180", url], check=True, capture_output=True,
    ).stdout


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_bytes(content)
    temporary.replace(path)


def validate_csv(content, required=None):
    reader = csv.reader(io.StringIO(content.decode("utf-8-sig")))
    header = next(reader, [])
    if len(header) < 2 or (required and required not in header):
        raise ValueError("Response is not the expected CSV")
    rows = sum(1 for row in reader if any(row))
    if not rows:
        raise ValueError("CSV contains no observations")
    return rows


def obtain(path, url, force, validator):
    if force or not path.exists():
        content = fetch(url)
        validator(content)
        atomic_write(path, content)
    else:
        validator(path.read_bytes())
    print(f"Ready: {path}", flush=True)
    return path.read_bytes()


def workbook_valid(content):
    book = load_workbook(io.BytesIO(content), read_only=True)
    book.close()


def export_workbook(path):
    """Export every worksheet separately so headers/schema changes are retained."""
    book = load_workbook(path, read_only=True, data_only=True)
    outputs = []
    try:
        for index, sheet in enumerate(book.worksheets, 1):
            name = re.sub(r"[^A-Za-z0-9_-]+", "-", sheet.title).strip("-")
            target = path.parent / "csv" / f"{path.stem}-{index:02d}-{name}.csv"
            buffer = io.StringIO(newline="")
            writer = csv.writer(buffer)
            count = 0
            for row in sheet.iter_rows(values_only=True):
                if not any(value is not None for value in row):
                    continue
                writer.writerow([
                    value.isoformat(sep=" ") if isinstance(value, datetime)
                    else value.isoformat() if isinstance(value, date) else value
                    for value in row
                ])
                count += 1
            if count < 2:
                raise ValueError(f"Empty worksheet: {path}: {sheet.title}")
            atomic_write(target, buffer.getvalue().encode("utf-8"))
            outputs.append((target, count - 1, sheet.title))
    finally:
        book.close()
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=2022)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--station-id", type=int, default=51459,
                        help="ECCC station ID (default: Toronto Intl A / Pearson)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--force", action="store_true", help="Refresh cached downloads")
    args = parser.parse_args()
    if not 2018 <= args.start_year <= args.end_year <= 2024:
        parser.error("Choose annual archives between 2018 and 2024 inclusive")
    root = args.output_dir.resolve()
    records = []

    def record(path, url, **details):
        content = path.read_bytes()
        records.append({"path": str(path.relative_to(root)), "source_url": url,
                        "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(),
                        **details})
        atomic_write(root / "manifest.json", json.dumps({
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "start_year": args.start_year, "end_year": args.end_year,
            "station_id": args.station_id, "files": records,
        }, indent=2).encode("utf-8"))

    # Discover all resources before downloading; never silently omit a mode/year.
    selections, lookups = [], []
    for mode in ("subway", "bus", "streetcar"):
        url = CKAN + "?" + urlencode({"id": f"ttc-{mode}-delay-data"})
        metadata = json.loads(fetch(url))
        if not metadata.get("success"):
            raise ValueError(f"CKAN lookup failed for {mode}")
        snapshot = root / "ttc" / mode / "package.json"
        atomic_write(snapshot, json.dumps(metadata, indent=2).encode("utf-8"))
        record(snapshot, url)
        for year in range(args.start_year, args.end_year + 1):
            matches = [r for r in metadata["result"]["resources"]
                       if re.fullmatch(rf"ttc-{mode}-delay-data-{year}", r["name"], re.I)
                       and r["format"].upper() in ("CSV", "XLSX")]
            if not matches:
                raise ValueError(f"No annual {mode} archive for {year}; "
                                 "2025 onward uses a combined resource. Choose annual archives through 2024.")
            resource = sorted(matches, key=lambda r: r["format"].upper() != "CSV")[0]
            selections.append((mode, year, resource))
        if mode == "subway":
            for name, kind, filename in CODE_LOOKUPS:
                matches = [r for r in metadata["result"]["resources"]
                           if r["name"].strip() == name and r["format"].upper() == kind]
                if not matches:
                    raise ValueError(f"Subway code lookup not found: {name}")
                lookups.append((root / "ttc" / mode / "codes" / filename, matches[0]))

    for mode, year, resource in selections:
        extension = resource["format"].lower()
        path = root / "ttc" / mode / f"ttc-{mode}-delay-data-{year}.{extension}"
        obtain(path, resource["url"], args.force,
               workbook_valid if extension == "xlsx" else validate_csv)
        record(path, resource["url"], resource_id=resource["id"])
        if extension == "xlsx":
            for output, rows, sheet in export_workbook(path):
                record(output, resource["url"], derived_from=str(path.relative_to(root)),
                       worksheet=sheet, rows=rows)

    for path, resource in lookups:
        obtain(path, resource["url"], args.force, workbook_valid if path.suffix == ".xlsx"
               else lambda data: validate_csv(data, "CODE"))
        record(path, resource["url"], resource_id=resource["id"])

    for year in range(args.start_year, args.end_year + 1):
        # Hourly precipitation is not reported at Pearson; daily rain/snow totals are.
        url = WEATHER + "?" + urlencode({"format": "csv", "stationID": args.station_id,
            "Year": year, "Month": 1, "Day": 1, "timeframe": 2})
        path = root / "weather" / f"daily-{args.station_id}-{year}.csv"
        content = obtain(path, url, args.force, lambda data: validate_csv(data, "Total Precip (mm)"))
        rows = list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))
        if any(not r["Date/Time"].startswith(f"{year}-") for r in rows):
            raise ValueError(f"Weather dates do not match request: {path}")
        record(path, url, rows=len(rows), station_name=rows[0]["Station Name"],
               time_basis="Local standard date")
        for month in range(1, 13):
            url = WEATHER + "?" + urlencode({"format": "csv", "stationID": args.station_id,
                "Year": year, "Month": month, "Day": 1, "timeframe": 1})
            path = root / "weather" / f"hourly-{args.station_id}-{year}-{month:02d}.csv"
            content = obtain(path, url, args.force,
                             lambda data: validate_csv(data, "Date/Time (LST)"))
            rows = list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))
            if any(not r["Date/Time (LST)"].startswith(f"{year}-{month:02d}-") for r in rows):
                raise ValueError(f"Weather dates do not match request: {path}")
            if not any(r.get("Temp (°C)") for r in rows):
                raise ValueError(f"No temperature observations: {path}")
            record(path, url, rows=len(rows), station_name=rows[0]["Station Name"],
                   time_basis="Local standard time (UTC-05:00 for Toronto; no DST)")
    print(f"Complete: {len(records)} files recorded in {root / 'manifest.json'}")


if __name__ == "__main__":
    main()
