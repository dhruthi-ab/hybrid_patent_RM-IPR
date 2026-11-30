from __future__ import annotations

import argparse
from pathlib import Path
import json

from patent_metadata_upgrade.normalizer import normalize_source_file

def main():
    parser = argparse.ArgumentParser(
        description="Audit and normalize patent metadata without modifying the source file."
    )
    parser.add_argument("--source", required=True, help="Raw source CSV/Parquet/JSON.")
    parser.add_argument("--output", required=True, help="New normalized CSV path.")
    parser.add_argument(
        "--source-name",
        default="Operator-supplied authoritative export",
        help="Name of the authoritative source/dataset.",
    )
    parser.add_argument(
        "--retrieval-date",
        default=None,
        help="Actual source retrieval timestamp/date, e.g. 2026-11-30T12:00:00Z.",
    )
    args = parser.parse_args()

    result = normalize_source_file(
        source_path=args.source,
        output_path=args.output,
        source_name=args.source_name,
        retrieval_date=args.retrieval_date,
    )
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
