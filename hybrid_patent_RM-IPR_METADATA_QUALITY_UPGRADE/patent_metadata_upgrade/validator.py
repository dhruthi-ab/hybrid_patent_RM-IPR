from __future__ import annotations

import re
from typing import Iterable

import pandas as pd

SUSPICIOUS_PATTERNS = {
    "synthetic_assignee": re.compile(r"^\s*USPTO Published Assignee\s*$", re.I),
    "synthetic_inventor": re.compile(r"^\s*Inventor Group \d+\s*$", re.I),
    "synthetic_cpc": re.compile(r"^[A-HY]\d{2}$", re.I),
    "synthetic_filing_date_year": re.compile(r"^202[1-4]-"),
    "synthetic_claim_template": re.compile(
        r"control system configured to execute the technical operations described in the specification",
        re.I,
    ),
    "synthetic_source_url": re.compile(
        r"^https://patents\.google\.com/patent/US\d+B2/en/?$",
        re.I,
    ),
}

ID_PATTERNS = [
    re.compile(r"^[A-Z]{2}\d+[A-Z]\d?$"),   # e.g. US1234567B2
    re.compile(r"^\d{4}/\d{7}[A-Z]\d?$"),   # common publication-style representation
    re.compile(r"^\d{7,}$"),                # numeric patent/publication identifiers
]

DATE_COLUMNS = [
    "priority_date",
    "filing_date",
    "publication_date",
]

ALIASES = {
    "publication_id": [
        "publication_id", "publication_number", "patent_publication_number",
        "patent_id", "pgpub_id", "document_id", "doc_id"
    ],
    "family_id": [
        "family_id", "simple_family_id", "patent_family_id", "family"
    ],
    "claims": ["claims", "claim_text", "claims_text", "claim"],
    "cpc": ["cpc", "cpc_class", "cpc_code", "cpc_codes", "cpc_classes"],
    "ipc": ["ipc", "ipc_class", "ipc_code", "ipc_codes", "ipc_classes"],
    "assignee": ["assignee", "assignees", "current_assignee", "applicant"],
    "inventor": ["inventor", "inventors"],
    "source_url": ["source_url", "url", "patent_url", "document_url"],
}

def _first_existing(df: pd.DataFrame, names: Iterable[str]) -> str | None:
    lower = {str(c).lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lower:
            return lower[name.lower()]
    return None

def _looks_synthetic(value: object, kind: str) -> bool:
    if value is None or pd.isna(value):
        return False
    text = str(value).strip()
    pattern = SUSPICIOUS_PATTERNS.get(kind)
    return bool(pattern and pattern.search(text))

def audit_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per input row with conservative metadata-quality findings."""
    out = pd.DataFrame({"row_number": range(len(df))})
    out["metadata_status"] = "review"

    pub_col = _first_existing(df, ALIASES["publication_id"])
    fam_col = _first_existing(df, ALIASES["family_id"])
    claims_col = _first_existing(df, ALIASES["claims"])
    cpc_col = _first_existing(df, ALIASES["cpc"])
    ipc_col = _first_existing(df, ALIASES["ipc"])
    assignee_col = _first_existing(df, ALIASES["assignee"])
    inventor_col = _first_existing(df, ALIASES["inventor"])
    url_col = _first_existing(df, ALIASES["source_url"])

    findings = [[] for _ in range(len(df))]

    if pub_col is None:
        for i in range(len(df)):
            findings[i].append("missing_publication_or_document_identifier")
    else:
        for i, value in enumerate(df[pub_col]):
            if pd.isna(value) or not str(value).strip():
                findings[i].append("missing_publication_or_document_identifier")
            elif not any(p.match(str(value).strip()) for p in ID_PATTERNS):
                findings[i].append("identifier_format_requires_review")

    if fam_col is None:
        for i in range(len(df)):
            findings[i].append("family_identifier_not_supplied")
    else:
        for i, value in enumerate(df[fam_col]):
            if pd.isna(value) or not str(value).strip():
                findings[i].append("family_identifier_missing")

    if claims_col is not None:
        for i, value in enumerate(df[claims_col]):
            if _looks_synthetic(value, "synthetic_claim_template"):
                findings[i].append("synthetic_claim_template_detected")
    else:
        for i in range(len(df)):
            findings[i].append("claims_not_supplied")

    if cpc_col is not None:
        for i, value in enumerate(df[cpc_col]):
            if _looks_synthetic(value, "synthetic_cpc"):
                findings[i].append("generic_cpc_like_code_requires_source_verification")
    else:
        for i in range(len(df)):
            findings[i].append("cpc_not_supplied")

    if ipc_col is None:
        for i in range(len(df)):
            findings[i].append("ipc_not_supplied")

    if assignee_col is not None:
        for i, value in enumerate(df[assignee_col]):
            if _looks_synthetic(value, "synthetic_assignee"):
                findings[i].append("synthetic_assignee_detected")
    else:
        for i in range(len(df)):
            findings[i].append("assignee_not_supplied")

    if inventor_col is not None:
        for i, value in enumerate(df[inventor_col]):
            if _looks_synthetic(value, "synthetic_inventor"):
                findings[i].append("synthetic_inventor_detected")
    else:
        for i in range(len(df)):
            findings[i].append("inventor_not_supplied")

    if url_col is not None:
        for i, value in enumerate(df[url_col]):
            if _looks_synthetic(value, "synthetic_source_url"):
                findings[i].append("generated_google_patents_url_pattern_detected")
    else:
        for i in range(len(df)):
            findings[i].append("source_url_not_supplied")

    # Date parsing is deliberately non-destructive.
    for col_name in DATE_COLUMNS:
        col = _first_existing(df, [col_name])
        if col is None:
            for i in range(len(df)):
                findings[i].append(f"{col_name}_not_supplied")
            continue
        parsed = pd.to_datetime(df[col], errors="coerce")
        for i, value in enumerate(df[col]):
            if pd.notna(value) and pd.isna(parsed.iloc[i]):
                findings[i].append(f"invalid_{col_name}")

    out["findings"] = [";".join(x) if x else "no_obvious_quality_issue" for x in findings]
    out["metadata_status"] = [
        "needs_replacement" if any(
            token in f for token in [
                "synthetic_", "generated_", "invalid_", "missing_publication"
            ]
        ) else "review"
        for f in out["findings"]
    ]
    return out
