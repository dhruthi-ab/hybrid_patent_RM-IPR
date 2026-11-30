
from __future__ import annotations

import pandas as pd

FAMILY_ALIASES = (
    "family_id",
    "simple_family_id",
    "patent_family_id",
    "family",
)


def find_family_column(df: pd.DataFrame) -> str | None:
    """Return the first explicit family-ID column present."""
    lower = {str(c).strip().lower(): c for c in df.columns}
    for alias in FAMILY_ALIASES:
        if alias in lower:
            return lower[alias]
    return None


def normalize_family_ids(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add canonical family_id from an existing explicit family field.

    No family relationship is inferred. If no family field exists, family_id
    remains blank.
    """
    out = df.copy()
    col = find_family_column(out)

    if col is None:
        out["family_id"] = ""
    else:
        out["family_id"] = out[col].fillna("").astype(str).str.strip()

    return out


def deduplicate_families(
    ranked_results: pd.DataFrame,
    top_k: int,
    max_members_per_family: int = 1,
) -> tuple[pd.DataFrame, dict]:
    """
    Deduplicate an already-ranked/re-ranked result set.

    The input must already be ordered by the existing search engine's final
    ranking signal. Missing family IDs are kept as independent records.
    """
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if max_members_per_family < 1:
        raise ValueError("max_members_per_family must be >= 1")

    if ranked_results is None or ranked_results.empty:
        return ranked_results.copy(), {
            "input_candidates": 0,
            "output_results": 0,
            "families_seen": 0,
            "family_duplicates_removed": 0,
            "family_dedup_applied": True,
        }

    work = normalize_family_ids(ranked_results)

    selected = []
    family_counts = {}
    families_seen = set()
    duplicates_removed = 0

    for _, row in work.iterrows():
        family_id = str(row.get("family_id", "")).strip()

        if family_id:
            families_seen.add(family_id)
            count = family_counts.get(family_id, 0)

            if count >= max_members_per_family:
                duplicates_removed += 1
                continue

            family_counts[family_id] = count + 1
            representative = count == 0
        else:
            # Unknown family: do not collapse unrelated records.
            representative = False

        item = row.to_dict()
        item["family_dedup_applied"] = True
        item["family_representative"] = bool(representative)
        item["family_rank_before_dedup"] = len(selected) + 1
        selected.append(item)

        if len(selected) >= top_k:
            break

    out = pd.DataFrame(selected)

    base_cols = [c for c in ranked_results.columns if c in out.columns]
    added_cols = [
        c for c in [
            "family_id",
            "family_dedup_applied",
            "family_rank_before_dedup",
            "family_representative",
        ]
        if c in out.columns and c not in base_cols
    ]
    out = out[base_cols + added_cols].reset_index(drop=True)

    return out, {
        "input_candidates": int(len(ranked_results)),
        "output_results": int(len(out)),
        "families_seen": int(len(families_seen)),
        "family_duplicates_removed": int(duplicates_removed),
        "family_dedup_applied": True,
    }
