
from __future__ import annotations

import re
from typing import Iterable

import pandas as pd

CPC_COLUMNS = (
    "cpc",
    "cpc_class",
    "cpc_code",
    "cpc_codes",
    "cpc_classes",
    "cpc_symbol",
    "cpc_symbols",
)

IPC_COLUMNS = (
    "ipc",
    "ipc_class",
    "ipc_code",
    "ipc_codes",
    "ipc_classes",
    "ipc_symbol",
    "ipc_symbols",
)

ALL_CLASSIFICATION_COLUMNS = CPC_COLUMNS + IPC_COLUMNS

# Conservative symbol characters. Classification fields may contain multiple
# symbols separated by commas, semicolons, pipes, or whitespace.
SYMBOL_RE = re.compile(r"^[A-HY]\d{2}[A-Z]?(?:\d+)?(?:/\d{1,4})?(?:\s*[A-Z]\d+)?$", re.I)


def _first_column(df: pd.DataFrame, aliases: Iterable[str]) -> str | None:
    lower = {str(c).strip().lower(): c for c in df.columns}
    for alias in aliases:
        if alias.lower() in lower:
            return lower[alias.lower()]
    return None


def detect_classification_columns(df: pd.DataFrame) -> dict:
    return {
        "cpc": _first_column(df, CPC_COLUMNS),
        "ipc": _first_column(df, IPC_COLUMNS),
    }


def normalize_symbol(value: object) -> str:
    """
    Normalize a CPC/IPC symbol for comparison.

    This does not invent missing hierarchy. It only removes common formatting
    whitespace and separators while preserving the symbol structure.
    """
    if value is None or pd.isna(value):
        return ""

    text = str(value).strip().upper()
    text = re.sub(r"\s+", "", text)
    text = text.replace(";", ",")
    return text


def parse_codes(codes) -> list[str]:
    """
    Parse one or more requested classification symbols.

    Supports:
      - list/tuple/set
      - comma-separated string
      - semicolon-separated string
      - newline-separated string
    """
    if codes is None:
        return []

    if isinstance(codes, (list, tuple, set)):
        raw = []
        for item in codes:
            raw.extend(re.split(r"[,;\n|]+", str(item)))
    else:
        raw = re.split(r"[,;\n|]+", str(codes))

    result = []
    seen = set()

    for item in raw:
        code = normalize_symbol(item)
        if not code:
            continue
        if code not in seen:
            result.append(code)
            seen.add(code)

    return result


def validate_requested_codes(codes: Iterable[str]) -> tuple[list[str], list[str]]:
    valid = []
    invalid = []

    for code in codes:
        # Allow broad hierarchy prefixes such as G06F and H04L.
        broad = bool(re.fullmatch(r"[A-HY]\d{2}[A-Z]?", code, flags=re.I))
        if broad or SYMBOL_RE.fullmatch(code):
            valid.append(code)
        else:
            invalid.append(code)

    return valid, invalid


def _split_source_symbols(value: object) -> list[str]:
    if value is None or pd.isna(value):
        return []

    text = str(value).strip().upper()

    # Keep common classification separators. Whitespace between section/class
    # components is removed later.
    parts = re.split(r"[,;|\n]+", text)

    # Some exports place multiple codes separated only by spaces. Split only
    # when a new section/class pattern starts, avoiding aggressive tokenization.
    expanded = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        chunks = re.split(r"(?=\b[A-HY]\d{2}[A-Z]?\s*\d)", part)
        expanded.extend(chunks)

    return [normalize_symbol(x) for x in expanded if normalize_symbol(x)]


def symbol_match(
    source_symbols: Iterable[str],
    requested_codes: Iterable[str],
    match_mode: str = "prefix",
) -> tuple[bool, str, list[str]]:
    """
    Return (matched, match_type, matched_requested_codes).

    match_mode:
      exact  -> exact normalized symbol only
      prefix -> requested symbol is a hierarchical prefix
    """
    source = [normalize_symbol(x) for x in source_symbols if normalize_symbol(x)]
    requested = [normalize_symbol(x) for x in requested_codes if normalize_symbol(x)]

    if not source or not requested:
        return False, "none", []

    exact_hits = []
    prefix_hits = []

    for req in requested:
        for src in source:
            if src == req:
                exact_hits.append(req)
                break

            if match_mode == "prefix" and src.startswith(req):
                prefix_hits.append(req)
                break

    if exact_hits:
        return True, "exact", sorted(set(exact_hits))

    if prefix_hits:
        return True, "prefix", sorted(set(prefix_hits))

    return False, "none", []


def apply_classification_filter(
    df: pd.DataFrame,
    classification_codes,
    classification_type: str = "auto",
    match_mode: str = "prefix",
    filter_mode: str = "strict",
    match_all: bool = False,
    boost: float = 0.10,
) -> tuple[pd.DataFrame, dict]:
    """
    Apply CPC/IPC matching to a candidate dataframe.

    `strict`: remove nonmatching records.
    `boost`: keep all records and add a score boost to matches.

    The function never creates CPC/IPC values.
    """
    if filter_mode not in {"strict", "boost"}:
        raise ValueError("filter_mode must be 'strict' or 'boost'")
    if match_mode not in {"exact", "prefix"}:
        raise ValueError("match_mode must be 'exact' or 'prefix'")
    if classification_type not in {"auto", "cpc", "ipc"}:
        raise ValueError("classification_type must be 'auto', 'cpc', or 'ipc'")
    if boost < 0:
        raise ValueError("boost must be >= 0")

    requested = parse_codes(classification_codes)
    valid, invalid = validate_requested_codes(requested)

    cols = detect_classification_columns(df)

    if classification_type == "cpc":
        source_cols = [cols["cpc"]] if cols["cpc"] else []
    elif classification_type == "ipc":
        source_cols = [cols["ipc"]] if cols["ipc"] else []
    else:
        source_cols = [c for c in [cols["cpc"], cols["ipc"]] if c]

    work = df.copy()

    if not valid:
        work["classification_match"] = False
        work["classification_match_type"] = "none"
        work["classification_matched_codes"] = ""
        work["classification_boost"] = 0.0
        work["classification_score"] = (
            work["hybrid_score"].astype(float) if "hybrid_score" in work.columns else 0.0
        )
        return work if filter_mode == "boost" else work.iloc[0:0].copy(), {
            "status": "no_valid_codes",
            "requested_codes": requested,
            "valid_codes": [],
            "invalid_codes": invalid,
            "candidate_count": int(len(df)),
            "match_count": 0,
            "removed_count": int(len(df)) if filter_mode == "strict" else 0,
            "classification_type": classification_type,
            "match_mode": match_mode,
            "filter_mode": filter_mode,
            "cpc_column": cols["cpc"],
            "ipc_column": cols["ipc"],
        }

    if not source_cols:
        work["classification_match"] = False
        work["classification_match_type"] = "no_source_column"
        work["classification_matched_codes"] = ""
        work["classification_boost"] = 0.0
        work["classification_score"] = (
            work["hybrid_score"].astype(float) if "hybrid_score" in work.columns else 0.0
        )
        return work if filter_mode == "boost" else work.iloc[0:0].copy(), {
            "status": "classification_columns_missing",
            "requested_codes": requested,
            "valid_codes": valid,
            "invalid_codes": invalid,
            "candidate_count": int(len(df)),
            "match_count": 0,
            "removed_count": int(len(df)) if filter_mode == "strict" else 0,
            "classification_type": classification_type,
            "match_mode": match_mode,
            "filter_mode": filter_mode,
            "cpc_column": cols["cpc"],
            "ipc_column": cols["ipc"],
        }

    matches = []
    types = []
    matched_codes = []

    for _, row in work.iterrows():
        row_hits = []
        row_types = []

        for col in source_cols:
            for src in _split_source_symbols(row.get(col, "")):
                matched, mtype, hits = symbol_match(
                    [src], valid, match_mode=match_mode
                )
                if matched:
                    row_hits.extend(hits)
                    row_types.append(mtype)

        unique_hits = sorted(set(row_hits))

        if match_all:
            matched = len(unique_hits) == len(set(valid))
        else:
            matched = bool(unique_hits)

        if matched:
            mtype = "exact" if "exact" in row_types else "prefix"
        else:
            mtype = "none"

        matches.append(matched)
        types.append(mtype)
        matched_codes.append(",".join(unique_hits))

    work["classification_match"] = matches
    work["classification_match_type"] = types
    work["classification_matched_codes"] = matched_codes

    # Exact match gets the same configurable boost as prefix match; the
    # match_type remains visible so users can distinguish them.
    work["classification_boost"] = [
        float(boost) if x else 0.0 for x in matches
    ]

    base_score = (
        pd.to_numeric(work["hybrid_score"], errors="coerce").fillna(0.0)
        if "hybrid_score" in work.columns
        else pd.Series(0.0, index=work.index)
    )

    work["classification_score"] = base_score + work["classification_boost"]

    match_count = int(sum(matches))

    if filter_mode == "strict":
        result = work[work["classification_match"]].copy()
        result = result.sort_values(
            "classification_score", ascending=False
        ).reset_index(drop=True)
        status = "matched" if match_count else "no_matches"
        removed = int(len(work) - len(result))
    else:
        result = work.sort_values(
            "classification_score", ascending=False
        ).reset_index(drop=True)
        status = "boost_applied_no_matches" if match_count == 0 else "boost_applied"
        removed = 0

    report = {
        "status": status,
        "requested_codes": requested,
        "valid_codes": valid,
        "invalid_codes": invalid,
        "candidate_count": int(len(df)),
        "match_count": match_count,
        "removed_count": removed,
        "classification_type": classification_type,
        "match_mode": match_mode,
        "filter_mode": filter_mode,
        "match_all": bool(match_all),
        "boost": float(boost),
        "cpc_column": cols["cpc"],
        "ipc_column": cols["ipc"],
    }

    return result, report
