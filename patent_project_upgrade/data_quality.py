"""Dataset validation and provenance helpers for the patent retrieval project.

This module does not verify patent authenticity by itself. It checks structural
quality and makes provenance/verification status explicit.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any
import pandas as pd

REQUIRED_COLUMNS = {"patent_id", "title", "abstract"}
OPTIONAL_COLUMNS = {
    "claims", "cpc_class", "ipc_section", "filing_date", "publication_date",
    "assignee", "inventor", "source_url", "record_type", "verification_status",
    "family_id", "source_dataset", "source_record_id"
}

def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def validate_patent_csv(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    warnings = []
    if df.empty:
        warnings.append("Dataset contains no rows.")
    ids = df["patent_id"].astype(str).str.strip()
    blank_ids = int(ids.eq("").sum())
    duplicate_ids = int(ids[ids.ne("")].duplicated().sum())
    blank_abstracts = int(df["abstract"].astype(str).str.strip().eq("").sum())
    blank_titles = int(df["title"].astype(str).str.strip().eq("").sum())
    if blank_ids:
        warnings.append(f"{blank_ids} rows have blank identifiers.")
    if duplicate_ids:
        warnings.append(f"{duplicate_ids} duplicate non-empty identifiers.")
    if blank_abstracts:
        warnings.append(f"{blank_abstracts} rows have blank abstracts.")
    if blank_titles:
        warnings.append(f"{blank_titles} rows have blank titles.")
    if "verification_status" not in df:
        warnings.append("No verification_status column: authenticity is unverified.")
    if "record_type" not in df:
        warnings.append("No record_type column: real/synthetic provenance is unknown.")
    if "source_url" not in df:
        warnings.append("No source_url column.")
    else:
        bad_urls = int((~df["source_url"].astype(str).str.startswith(("https://", "http://")) &
                        df["source_url"].astype(str).str.strip().ne("")).sum())
        if bad_urls:
            warnings.append(f"{bad_urls} non-empty source URLs are not HTTP(S).")
    return {
        "path": str(path),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "sha256": sha256_file(path),
        "blank_ids": blank_ids,
        "duplicate_ids": duplicate_ids,
        "blank_titles": blank_titles,
        "blank_abstracts": blank_abstracts,
        "warnings": warnings,
        "authenticity_established": bool(
            "verification_status" in df and
            df["verification_status"].astype(str).str.lower().eq("verified").all()
        ) if len(df) else False,
    }

def write_manifest(dataset_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    report = validate_patent_csv(dataset_path)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
