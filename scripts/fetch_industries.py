#!/usr/bin/env python3
"""Download or read the French daily industry archive and normalize its first table."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from urllib.request import urlopen
from zipfile import ZipFile

SOURCE = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
    "ftp/49_Industry_Portfolios_daily_CSV.zip"
)
FIRST = "19990101"
LAST = "20251231"


def extract(archive):
    with ZipFile(io.BytesIO(archive)) as bundle:
        members = [name for name in bundle.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError("Expected one CSV in the archive")
        lines = bundle.read(members[0]).decode("utf-8-sig").splitlines()
    vintage = re.search(r"using the (\d{6}) CRSP database", "\n".join(lines[:10]))
    section = next(i for i, line in enumerate(lines) if line.strip() ==
                   "Average Value Weighted Returns -- Daily")
    table = csv.reader(lines[section + 1:])
    header = [name.strip() for name in next(table)]
    if len(header) != 50 or header[0] or len(set(header)) != 50:
        raise ValueError("Expected a date and 49 unique industry names")

    previous = ""
    for row in table:
        if not row or not re.fullmatch(r"\d{8}", row[0].strip()):
            break
        date = row[0].strip()
        if date <= previous:
            raise ValueError(f"Unordered source date {date}")
        previous = date
        if not FIRST <= date <= LAST:
            continue
        if len(row) != len(header):
            raise ValueError(f"Unexpected field count on {date}")
        values = [float(value) for value in row[1:]]
        if any(not (-100.0 < value < float("inf")) or value == -99.99 for value in values):
            raise ValueError(f"Missing or invalid industry return on {date}")
        yield date, [format(value / 100.0, ".10g") for value in values], header[1:], vintage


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
    rows = list(extract(archive))
    if not rows or rows[0][0][:4] != FIRST[:4] or rows[-1][0][:4] != LAST[:4]:
        raise ValueError("Source does not cover the full research sample")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["date", *rows[0][2]])
        writer.writerows([date, *values] for date, values, _, _ in rows)
    vintage = rows[0][3]
    meta = {
        "source": SOURCE,
        "crsp_vintage": vintage.group(1) if vintage else None,
        "archive_sha256": hashlib.sha256(archive).hexdigest(),
        "normalized_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "first_session": rows[0][0],
        "last_session": rows[-1][0],
        "sessions": len(rows),
        "industries": rows[0][2],
        "units": "daily simple returns as decimals, value-weighted"
    }
    args.output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {len(rows)} daily observations to {args.output}")


if __name__ == "__main__":
    main()
