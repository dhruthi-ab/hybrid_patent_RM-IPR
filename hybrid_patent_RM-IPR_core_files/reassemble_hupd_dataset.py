#!/usr/bin/env python3
"""Rebuild the original HUPD CSV from the GitHub-friendly CSV shards."""
from pathlib import Path
import csv
import sys

DATA_DIR = Path(__file__).resolve().parent / "data"
PARTS = [
    DATA_DIR / "patents_verified_hupd_5k.part1.csv",
    DATA_DIR / "patents_verified_hupd_5k.part2.csv",
    DATA_DIR / "patents_verified_hupd_5k.part3.csv",
]
OUTPUT = DATA_DIR / "patents_verified_hupd_5k.csv"

def main():
    missing = [str(p) for p in PARTS if not p.is_file()]
    if missing:
        print("Missing dataset part(s):", *missing, sep="\n  ", file=sys.stderr)
        return 1

    with OUTPUT.open("w", newline="", encoding="utf-8") as out_f:
        writer = None
        expected_header = None
        total = 0
        for part in PARTS:
            with part.open("r", newline="", encoding="utf-8-sig") as in_f:
                reader = csv.reader(in_f)
                header = next(reader, None)
                if header is None:
                    raise ValueError(f"{part} is empty")
                if expected_header is None:
                    expected_header = header
                    writer = csv.writer(out_f)
                    writer.writerow(header)
                elif header != expected_header:
                    raise ValueError(f"Column header mismatch in {part}")
                for row in reader:
                    writer.writerow(row)
                    total += 1

    print(f"Created {OUTPUT} with {total:,} data rows.")
    print("This reconstructed file is about 44 MB; do not upload it through GitHub's web UI.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
