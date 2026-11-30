from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
from typing import Iterable

import pandas as pd

from .validator import audit_dataframe

FIELD_ALIASES = {
    "publication_id": [
        "publication_id", "publication_number", "patent_publication_number",
        "patent_id", "pgpub_id", "document_id", "doc_id"
    ],
    "application_id": [
        "application_id", "application_number", "app_id", "appl_id"
    ],
    "family_id": [
        "family_id", "simple_family_id", "patent_family_id", "family"
    ],
    "title": ["title", "invention_title", "patent_title"],
    "abstract": ["abstract", "abstract_text"],
    "claims": ["claims", "claim_text", "claims_text", "claim"],
    "priority_date": [
        "priority_date", "earliest_priority_date", "earliest_priority",
        "priority", "first_priority_date"
    ],
    "filing_date": ["filing_date", "application_date", "date_filed", "filing"],
    "publication_date": [
        "publication_date", "pub_date", "date_published", "publication"
    ],
    "cpc": ["cpc", "cpc_class", "cpc_code", "cpc_codes", "cpc_classes"],
    "ipc": ["ipc", "ipc_class", "ipc_code", "ipc_codes", "ipc_classes"],
    "inventor": ["inventor", "inventors", "inventor_name", "inventor_names"],
    "assignee": [
        "assignee", "assignees", "current_assignee", "applicant",
        "applicant_name", "assignee_name"
    ],
    "citations": [
        "citation_ids", "citations", "backward_citations",
        "cited_patents", "references"
    ],
    "forward_citations": [
        "forward_citations", "cited_by", "forward_citation_ids"
    ],
    "source_url": ["source_url", "url", "patent_url", "document_url"],
}

def _first_existing(df: pd.DataFrame, names: Iterable[str]) -> str | None:
    lower = {str(c).lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lower:
            return lower[name.lower()]
    return None

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def _read(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix in {".json"}:
        return pd.read_json(path)
    raise ValueError(f"Unsupported input format: {suffix}. Use CSV, Parquet, or JSON.")

def _clean_text(value):
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()

def normalize_source_file(
    source_path: str,
    output_path: str,
    source_name: str,
    retrieval_date: str | None = None,
) -> dict:
    """
    Normalize an authoritative export without overwriting the source.

    Missing metadata is left blank. No patent identifier, family ID, CPC/IPC,
    claim, date, inventor or assignee is generated.
    """
    src = Path(source_path).resolve()
    out = Path(output_path).resolve()
    if not src.exists():
        raise FileNotFoundError(src)
    if src == out:
        raise ValueError("Output must be different from the raw source file.")

    df = _read(src)
    audit = audit_dataframe(df)

    normalized = pd.DataFrame(index=df.index)

    for target, aliases in FIELD_ALIASES.items():
        col = _first_existing(df, aliases)
        normalized[target] = df[col] if col else ""

    # Preserve all original source columns with a prefix so nothing is lost.
    for col in df.columns:
        safe = str(col).strip().replace(" ", "_")
        normalized[f"source__{safe}"] = df[col]

    now = datetime.now(timezone.utc).isoformat()
    normalized["metadata_source"] = source_name
    normalized["source_dataset"] = src.name
    normalized["source_retrieved_at_utc"] = retrieval_date or ""
    normalized["processed_at_utc"] = now
    normalized["metadata_status"] = audit["metadata_status"]
    normalized["verification_notes"] = audit["findings"]

    # A row is only labelled source-backed when the identifier exists and no
    # synthetic-field signal was detected by this conservative audit.
    normalized["source_backed_identifier"] = normalized["publication_id"].map(
        lambda x: bool(_clean_text(x))
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    normalized.to_csv(out, index=False)

    audit_path = out.with_suffix(".validation.csv")
    audit.to_csv(audit_path, index=False)

    manifest = {
        "source_file": str(src),
        "source_sha256": _sha256(src),
        "source_dataset": src.name,
        "metadata_source": source_name,
        "source_retrieved_at_utc": retrieval_date or None,
        "processed_at_utc": now,
        "input_rows": int(len(df)),
        "output_rows": int(len(normalized)),
        "output_file": str(out),
        "validation_file": str(audit_path),
        "policy": {
            "generate_identifiers": False,
            "generate_family_ids": False,
            "generate_classifications": False,
            "generate_claims": False,
            "generate_dates": False,
            "generate_people_or_assignees": False,
        },
    }

    manifest_path = out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest
