#!/usr/bin/env python3
"""Download or read the French daily industry archive and normalize its first table."""
import argparse
import csv
import hashlib
import io
import json
from math import isfinite
from pathlib import Path
import re
from urllib.request import urlopen
from zipfile import ZipFile

SOURCE = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
    "ftp/49_Industry_Portfolios_daily_CSV.zip"
)
START = "19990101"
END = "20251231"
DAILY_TABLE = "Average Value Weighted Returns -- Daily"


def read_daily_returns(archive):
    with ZipFile(io.BytesIO(archive)) as bundle:
        members = [name for name in bundle.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError("Expected one CSV in the archive")
        lines = bundle.read(members[0]).decode("utf-8-sig").splitlines()
    vintage = re.search(r"using the (\d{6}) CRSP database", "\n".join(lines[:10]))
    section = next((i for i, line in enumerate(lines) if line.strip() == DAILY_TABLE), None)
    if section is None:
        raise ValueError(f"Missing table: {DAILY_TABLE}")
    table = csv.reader(lines[section + 1:])
    header = [name.strip() for name in next(table, [])]
    if len(header) != 50 or header[0] or len(set(header)) != 50:
        raise ValueError("Expected a date and 49 unique industry names")

    rows = []
    previous = ""
    for row in table:
        if not row or not re.fullmatch(r"\d{8}", row[0].strip()):
            break
        date = row[0].strip()
        if date <= previous:
            raise ValueError(f"Unordered source date {date}")
        previous = date
        if not START <= date <= END:
            continue
        if len(row) != len(header):
            raise ValueError(f"Unexpected field count on {date}")
        values = [float(value) for value in row[1:]]
        if any(not isfinite(value) or value <= -100.0 or value == -99.99 for value in values):
            raise ValueError(f"Missing or invalid industry return on {date}")
        rows.append([date, *(format(value / 100.0, ".10g") for value in values)])

    # Allow for holidays at the start and end of the published series.
    if not rows or rows[0][0] > "19990110" or rows[-1][0] < "20251224":
        raise ValueError("Source does not cover the full research sample")
    return header[1:], rows, vintage.group(1) if vintage else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path,
                        default=Path(".build/data/49_Industry_Portfolios_daily_CSV.zip"))
    parser.add_argument("--output", type=Path, default=Path(".build/data/industry_daily.csv"))
    args = parser.parse_args()
    if not args.archive.exists():
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(SOURCE, timeout=60) as response:
            data = response.read()
        if not data.startswith(b"PK"):
            raise ValueError("Source did not return a ZIP archive")
        args.archive.write_bytes(data)
    archive = args.archive.read_bytes()
    industries, rows, vintage = read_daily_returns(archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["date", *industries])
        writer.writerows(rows)
    meta = {
        "source": SOURCE,
        "crsp_vintage": vintage,
        "archive_sha256": hashlib.sha256(archive).hexdigest(),
        "normalized_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "first_session": rows[0][0],
        "last_session": rows[-1][0],
        "sessions": len(rows),
        "industries": industries,
        "units": "daily simple returns as decimals, value-weighted"
    }
    args.output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {len(rows)} daily observations to {args.output}")


if __name__ == "__main__":
    main()
