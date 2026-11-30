from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ALIASES = {
    "family_id": ["family_id", "simple_family_id", "patent_family_id", "family"],
    "priority_date": ["priority_date", "earliest_priority_date", "priority", "earliest_priority"],
    "publication_date": ["publication_date", "pub_date", "date_published", "publication"],
    "filing_date": ["filing_date", "application_date", "date_filed", "filing"],
    "cpc": ["cpc_class", "cpc", "cpc_codes", "cpc_classes"],
    "ipc": ["ipc_class", "ipc_section", "ipc", "ipc_codes", "ipc_classes"],
    "citations": ["citation_ids", "citations", "backward_citations", "cited_patents", "references"],
    "forward_citations": ["forward_citations", "cited_by", "forward_citation_ids"],
    "source_url": ["source_url", "url", "patent_url", "document_url"],
}

@dataclass
class PatentMetadata:
    patent_id: str
    family_id: str = ""
    priority_date: Optional[pd.Timestamp] = None
    publication_date: Optional[pd.Timestamp] = None
    filing_date: Optional[pd.Timestamp] = None


def _first_existing(df: pd.DataFrame, aliases: Sequence[str]) -> Optional[str]:
    for c in aliases:
        if c in df.columns:
            return c
    return None


def _as_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, (list, tuple, set)):
        return "; ".join(map(str, value))
    return str(value).strip()


def _split_ids(value: Any) -> List[str]:
    text = _as_text(value)
    if not text:
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            pass
    return [x.strip() for x in re.split(r"[;,|]\s*|\s{2,}", text) if x.strip()]


def normalize_patent_table(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize aliases without deleting original columns."""
    out = df.copy()
    for canonical, aliases in ALIASES.items():
        if canonical not in out.columns:
            src = _first_existing(out, aliases)
            if src:
                out[canonical] = out[src]
    for c in ["family_id", "cpc", "ipc", "citations", "forward_citations", "source_url"]:
        if c not in out.columns:
            out[c] = ""
    for c in ["priority_date", "publication_date", "filing_date"]:
        if c not in out.columns:
            out[c] = pd.NaT
        else:
            out[c] = pd.to_datetime(out[c], errors="coerce")
    if "patent_id" not in out.columns:
        raise ValueError("Dataset must contain patent_id.")
    return out


def group_patent_families(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """
    Group only on explicit family metadata. No invented family relationships.
    Returns a copy with `family_group` and `family_member_count`.
    """
    out = normalize_patent_table(df)
    if not out["family_id"].astype(str).str.strip().any():
        out["family_group"] = out["patent_id"].astype(str)
        out["family_member_count"] = 1
        return out, {}

    out["family_group"] = out["family_id"].astype(str).str.strip()
    out.loc[out["family_group"].eq(""), "family_group"] = out.loc[
        out["family_group"].eq(""), "patent_id"
    ].astype(str)
    counts = out["family_group"].value_counts()
    out["family_member_count"] = out["family_group"].map(counts).astype(int)
    members = {
        fam: g["patent_id"].astype(str).tolist()
        for fam, g in out.groupby("family_group")
        if len(g) > 1
    }
    return out, members


def deduplicate_by_family(
    results: pd.DataFrame,
    max_members_per_family: int = 1,
    score_column: str = "hybrid_score",
) -> pd.DataFrame:
    out, _ = group_patent_families(results)
    if "family_group" not in out.columns:
        return out
    sort_col = score_column if score_column in out.columns else None
    if sort_col:
        out = out.sort_values(sort_col, ascending=False, kind="stable")
    keep = out.groupby("family_group", sort=False).head(max_members_per_family)
    return keep.reset_index(drop=True)


def filter_by_classification(
    df: pd.DataFrame,
    cpc_prefixes: Optional[Sequence[str]] = None,
    ipc_prefixes: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    out = normalize_patent_table(df)
    mask = pd.Series(True, index=out.index)

    def contains_prefix(series: pd.Series, prefixes: Sequence[str]) -> pd.Series:
        pats = [re.escape(str(x).strip()) for x in prefixes if str(x).strip()]
        if not pats:
            return pd.Series(True, index=series.index)
        return series.astype(str).str.upper().str.contains(
            r"(^|[;,|\s])(?:" + "|".join(pats) + r")", regex=True, na=False
        )

    if cpc_prefixes:
        mask &= contains_prefix(out["cpc"], cpc_prefixes)
    if ipc_prefixes:
        mask &= contains_prefix(out["ipc"], ipc_prefixes)
    return out.loc[mask].copy()


def temporal_prior_art_filter(
    df: pd.DataFrame,
    relevant_date: str | datetime,
    date_basis: str = "publication",
    include_same_day: bool = True,
) -> Dict[str, Any]:
    """
    Classifies records relative to a supplied research cutoff.
    This is date filtering, not a legal conclusion about prior art.
    """
    out = normalize_patent_table(df)
    cutoff = pd.Timestamp(relevant_date)
    col = {
        "publication": "publication_date",
        "priority": "priority_date",
        "filing": "filing_date",
    }.get(date_basis)
    if not col:
        raise ValueError("date_basis must be publication, priority, or filing")

    dates = out[col]
    if include_same_day:
        earlier = dates.notna() & (dates <= cutoff)
        later = dates.notna() & (dates > cutoff)
    else:
        earlier = dates.notna() & (dates < cutoff)
        later = dates.notna() & (dates >= cutoff)

    unknown = dates.isna()
    classified = out.copy()
    classified["temporal_status"] = np.select(
        [earlier, later, unknown],
        ["earlier_or_same_cutoff", "later_than_cutoff", "unknown_date"],
        default="unknown_date",
    )
    return {
        "cutoff": cutoff.isoformat(),
        "date_basis": date_basis,
        "records": classified,
        "earlier": classified[earlier].copy(),
        "later": classified[later].copy(),
        "unknown_date": classified[unknown].copy(),
    }


def build_citation_network(
    df: pd.DataFrame,
    seed_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Builds an edge list from explicit citation metadata.
    It does not infer citations from text.
    """
    out = normalize_patent_table(df)
    known = set(out["patent_id"].astype(str))
    edges: List[Dict[str, str]] = []

    for _, row in out.iterrows():
        src = str(row["patent_id"])
        for dst in _split_ids(row.get("citations", "")):
            if dst:
                edges.append({"source": src, "target": dst, "type": "backward"})
        for dst in _split_ids(row.get("forward_citations", "")):
            if dst:
                edges.append({"source": dst, "target": src, "type": "forward"})

    edge_df = pd.DataFrame(edges, columns=["source", "target", "type"]).drop_duplicates()
    if seed_ids:
        seeds = set(map(str, seed_ids))
        relevant = edge_df["source"].isin(seeds) | edge_df["target"].isin(seeds)
        edge_df = edge_df.loc[relevant].copy()

    nodes = sorted(set(edge_df.get("source", pd.Series(dtype=str))) |
                   set(edge_df.get("target", pd.Series(dtype=str))) |
                   (set(map(str, seed_ids)) if seed_ids else set()))
    known_ratio = (
        float(edge_df["target"].isin(known).mean()) if len(edge_df) else 0.0
    )
    return {
        "nodes": nodes,
        "edges": edge_df,
        "known_target_ratio": known_ratio,
        "metadata_available": bool(len(edge_df)),
    }


def _clean_claims(text: str) -> List[str]:
    text = _as_text(text)
    if not text:
        return []
    chunks = re.split(r"(?:\n+|(?<=;)\s+|(?<=\.)\s+(?=[A-Z0-9]))", text)
    chunks = [re.sub(r"^\s*(?:\d+[\.\)]|[a-z][\.\)])\s*", "", x).strip() for x in chunks]
    return [x for x in chunks if len(x.split()) >= 2]


def analyze_claim_coverage(
    claim_text: str,
    references: pd.DataFrame,
    threshold: float = 0.35,
) -> Dict[str, Any]:
    """
    Produces separate single-reference and multi-reference coverage tables.
    Similarity is a research heuristic, not a legal determination.
    """
    refs = normalize_patent_table(references)
    claims = _clean_claims(claim_text)
    if not claims:
        return {"limitations": [], "single_reference": pd.DataFrame(), "multi_reference": pd.DataFrame()}

    ref_text = (
        refs.get("title", "").astype(str)
        + ". "
        + refs.get("abstract", "").astype(str)
        + ". "
        + refs.get("claims", "").astype(str)
    ).tolist()
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(claims + ref_text)
    claim_matrix = matrix[:len(claims)]
    ref_matrix = matrix[len(claims):]
    sims = cosine_similarity(claim_matrix, ref_matrix)

    single_rows = []
    for i, claim in enumerate(claims):
        best_idx = int(np.argmax(sims[i])) if len(refs) else -1
        best = float(sims[i, best_idx]) if best_idx >= 0 else 0.0
        single_rows.append({
            "limitation": claim,
            "best_reference": str(refs.iloc[best_idx]["patent_id"]) if best_idx >= 0 else "",
            "coverage_score": round(best, 4),
            "status": "strong_match" if best >= threshold else "not_strongly_matched",
        })

    # Multi-reference: which references collectively cross the threshold for each limitation.
    multi_rows = []
    for i, claim in enumerate(claims):
        matched = [
            str(refs.iloc[j]["patent_id"])
            for j, score in enumerate(sims[i])
            if float(score) >= threshold
        ]
        multi_rows.append({
            "limitation": claim,
            "supporting_references": "; ".join(matched),
            "reference_count": len(matched),
            "best_score": round(float(np.max(sims[i])) if len(refs) else 0.0, 4),
        })

    return {
        "limitations": claims,
        "single_reference": pd.DataFrame(single_rows),
        "multi_reference": pd.DataFrame(multi_rows),
        "note": "Multi-reference coverage is research evidence mapping, not a legal obviousness determination.",
    }


def build_evidence_provenance(
    results: pd.DataFrame,
    query: str,
) -> pd.DataFrame:
    out = normalize_patent_table(results)
    q_terms = set(re.findall(r"[A-Za-z0-9]{3,}", query.lower()))
    rows = []
    for _, r in out.iterrows():
        title = _as_text(r.get("title"))
        abstract = _as_text(r.get("abstract"))
        claims = _as_text(r.get("claims"))
        text = f"{title} {abstract} {claims}"
        tokens = set(re.findall(r"[A-Za-z0-9]{3,}", text.lower()))
        overlap = sorted(q_terms & tokens)
        rows.append({
            "patent_id": str(r["patent_id"]),
            "source_url": _as_text(r.get("source_url")),
            "evidence_source": "title/abstract/claims fields in supplied corpus",
            "matched_terms": ", ".join(overlap[:40]),
            "matched_term_count": len(overlap),
            "family_id": _as_text(r.get("family_id")),
            "priority_date": r.get("priority_date"),
            "publication_date": r.get("publication_date"),
        })
    return pd.DataFrame(rows)


def explain_retrieval(
    results: pd.DataFrame,
    query: str,
) -> pd.DataFrame:
    out = normalize_patent_table(results)
    rows = []
    for rank, (_, r) in enumerate(out.iterrows(), start=1):
        lexical = float(r.get("lexical_score", 0.0) or 0.0)
        semantic = float(r.get("semantic_score", 0.0) or 0.0)
        rerank = float(r.get("rerank_score", r.get("hybrid_score", 0.0)) or 0.0)
        reasons = []
        if lexical >= 0.6:
            reasons.append("strong lexical overlap")
        elif lexical >= 0.3:
            reasons.append("moderate lexical overlap")
        if semantic >= 0.75:
            reasons.append("strong semantic similarity")
        elif semantic >= 0.55:
            reasons.append("moderate semantic similarity")
        if "cpc" in r and _as_text(r.get("cpc")):
            reasons.append(f"CPC: {_as_text(r.get('cpc'))}")
        if "ipc" in r and _as_text(r.get("ipc")):
            reasons.append(f"IPC: {_as_text(r.get('ipc'))}")
        rows.append({
            "rank": rank,
            "patent_id": str(r["patent_id"]),
            "hybrid_score": round(float(r.get("hybrid_score", 0.0) or 0.0), 4),
            "lexical_score": round(lexical, 4),
            "semantic_score": round(semantic, 4),
            "rerank_score": round(rerank, 4),
            "why_ranked_high": "; ".join(reasons) if reasons else "score available but no additional explanation fields were present",
        })
    return pd.DataFrame(rows)


def calibrated_research_confidence(
    results: pd.DataFrame,
    provenance: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Transparent research-confidence heuristic. It is deliberately not presented as
    probability of legal correctness.
    """
    out = results.copy()
    if out.empty:
        return pd.DataFrame()
    score = pd.to_numeric(out.get("hybrid_score", 0.0), errors="coerce").fillna(0.0).clip(0, 1)
    lex = pd.to_numeric(out.get("lexical_score", 0.0), errors="coerce").fillna(0.0).clip(0, 1)
    sem = pd.to_numeric(out.get("semantic_score", 0.0), errors="coerce").fillna(0.0).clip(0, 1)

    metadata = pd.Series(0.0, index=out.index)
    for c in ["family_id", "priority_date", "publication_date", "source_url"]:
        if c in out.columns:
            metadata += out[c].astype(str).str.strip().ne("").astype(float) * 0.05
    metadata = metadata.clip(0, 0.2)

    confidence = (0.55 * score + 0.2 * lex + 0.2 * sem + metadata).clip(0, 1)
    result = out[["patent_id"]].copy()
    result["research_confidence"] = confidence.round(4)
    result["confidence_basis"] = "retrieval scores + available metadata; not a legal probability"
    return result


def record_feedback(
    feedback_path: str | Path,
    patent_id: str,
    label: str,
    query: str = "",
    note: str = "",
) -> None:
    path = Path(feedback_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "patent_id": str(patent_id),
        "label": str(label),
        "query": str(query),
        "note": str(note),
    }
    exists = path.exists()
    pd.DataFrame([row]).to_csv(path, mode="a", header=not exists, index=False, encoding="utf-8")


def apply_feedback_rerank(
    results: pd.DataFrame,
    feedback_path: str | Path,
    query: str,
) -> pd.DataFrame:
    path = Path(feedback_path)
    if not path.exists() or results.empty:
        return results.copy()
    fb = pd.read_csv(path).fillna("")
    if fb.empty:
        return results.copy()
    q = str(query).strip().lower()
    same = fb[fb["query"].astype(str).str.strip().str.lower().eq(q)]
    if same.empty:
        return results.copy()
    labels = same.groupby("patent_id")["label"].agg(list).to_dict()
    out = results.copy()
    bonus = []
    for pid in out["patent_id"].astype(str):
        labs = labels.get(pid, [])
        bonus.append(0.05 if "relevant" in labs and "irrelevant" not in labs else (-0.05 if "irrelevant" in labs else 0.0))
    out["feedback_adjustment"] = bonus
    out["feedback_adjusted_score"] = (
        pd.to_numeric(out.get("hybrid_score", 0.0), errors="coerce").fillna(0.0) + out["feedback_adjustment"]
    ).clip(0, 1)
    return out.sort_values("feedback_adjusted_score", ascending=False).reset_index(drop=True)
