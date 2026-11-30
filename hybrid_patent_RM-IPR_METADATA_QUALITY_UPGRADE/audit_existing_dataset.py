from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from patent_metadata_upgrade.validator import audit_dataframe

def main():
    parser = argparse.ArgumentParser(
        description="Audit an existing project dataset for suspicious/generated metadata."
    )
    parser.add_argument("--source", required=True, help="Existing CSV/Parquet file.")
    parser.add_argument("--report", required=True, help="CSV report path.")
    args = parser.parse_args()

    src = Path(args.source)
    if src.suffix.lower() == ".csv":
        df = pd.read_csv(src)
    elif src.suffix.lower() in {".parquet", ".pq"}:
        df = pd.read_parquet(src)
    else:
        raise ValueError("Use CSV or Parquet.")

    report = audit_dataframe(df)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.report, index=False)

    print(f"Audited {len(df)} records.")
    print(f"Report: {args.report}")
    print(report["metadata_status"].value_counts(dropna=False).to_string())

if __name__ == "__main__":
    main()
