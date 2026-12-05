"""Real Patent Benchmark Ingestion & Human-Reviewed Relevance Judgment Pipeline (Priority 1).

Replaces synthetic-only evaluation with:
1. Provenance-strict extraction/ingestion of authentic patent records (PatentsView v1, HUPD,
   ccdv/patent-classification, or sanitized local authentic abstracts without fabricated metadata).
2. Graded (0-3) human-reviewed relevance judgment store (`data/human_qrels_real_benchmark.json`),
   explicitly rejecting programmatic family-match labels as human judgments.
3. Inter-annotator agreement (Cohen's kappa) and graded nDCG@K evaluation metrics.
"""

from datetime import datetime, timezone
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from download_uspto import (
    _write_provenance_manifest,
    clean_extracted_title,
    download_and_format,
    normalize_patent_text,
)

RELEVANCE_GRADE_LABELS = {
    0: "0 - Not Relevant",
    1: "1 - Marginally Related",
    2: "2 - Relevant Prior Art",
    3: "3 - Highly Relevant / Anticipatory",
}


def sanitize_authentic_ccdv_corpus(
    source_csv: str = "data/uspto_patents_large.csv",
    out_csv: str = "data/patents_authentic_ccdv.csv",
    max_records: int = 1000,
) -> pd.DataFrame:
    """Extract authentic patent abstracts & IPC labels while stripping templated/fabricated metadata.

    Older local copies of `uspto_patents_large.csv` contain authentic `ccdv/patent-classification`
    abstracts alongside templated `patent_id`, `claims`, `filing_date`, and `assignee` placeholders.
    This function preserves only authentic text + IPC section and assigns honest `CCDV-REAL-*` IDs.
    """
    if not os.path.exists(source_csv):
        raise FileNotFoundError(f"Source CSV not found: {source_csv}")

    raw_df = pd.read_csv(source_csv).head(max_records)
    records: List[Dict] = []
    seen_abstracts = set()

    for idx, row in raw_df.iterrows():
        abstract = normalize_patent_text(row.get("abstract", ""))
        if not abstract or len(abstract) < 25:
            continue
        sig = abstract[:180].lower()
        if sig in seen_abstracts:
            continue
        seen_abstracts.add(sig)

        rec_id = f"CCDV-REAL-{idx + 1:04d}"
        title = clean_extracted_title(abstract)
        ipc_sec = str(row.get("ipc_section") or "").strip()

        records.append({
            "patent_id": rec_id,
            "publication_number": "",
            "application_number": "",
            "priority_number": "",
            "title": title,
            "abstract": abstract,
            "description": "",
            "claims": "",
            "cpc_class": "",
            "ipc_section": ipc_sec,
            "priority_date": "",
            "priority_date_status": "unavailable",
            "filing_date": "",
            "publication_date": "",
            "assignee": "",
            "inventor": "",
            "family_id": "",
            "family_id_source": "unavailable",
            "family_id_verified": False,
            "cited_patents": "",
            "cited_by_patents": "",
            "citation_source": "unavailable",
            "citations_verified": False,
            "source_url": "",
            "source_dataset": "ccdv/patent-classification (local_sanitized)",
            "source_record_id": f"uspto_patents_large_row_{idx + 1}",
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "data_provenance": "real:ccdv_patent_classification",
            "metadata_verified": False,
            "is_synthetic": False,
        })

    out_df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    _write_provenance_manifest(
        out_csv,
        out_df,
        source_desc="Sanitized authentic patent abstracts from ccdv/patent-classification (templated metadata stripped)",
        source_url="https://huggingface.co/datasets/ccdv/patent-classification",
        verified=False,
    )
    return out_df


def build_real_benchmark_from_sources(
    source: str = "local_authentic",
    out_csv: str = "data/patents_authentic_ccdv.csv",
    n_samples: int = 1000,
    api_key: Optional[str] = None,
) -> pd.DataFrame:
    """Ingest authentic patent records from `patentsview`, `hupd`, `ccdv`, or `local_authentic`."""
    src = source.strip().lower()
    if src == "local_authentic":
        if os.path.exists(out_csv):
            df = pd.read_csv(out_csv)
            if "is_synthetic" in df.columns and bool(df["is_synthetic"].astype(str).str.lower().isin(["true", "1"]).any()):
                raise ValueError("Target authentic corpus contains synthetic rows; refusing to treat as real benchmark.")
            return df
        return sanitize_authentic_ccdv_corpus(out_csv=out_csv, max_records=n_samples)

    if src in ("patentsview", "hupd", "ccdv"):
        df = download_and_format(out_path=out_csv, n_samples=n_samples, source=src, api_key=api_key)
        if df is None or df.empty:
            raise RuntimeError(f"Failed to download authentic patent records from source='{src}'.")
        return df

    raise ValueError(f"Unsupported real benchmark source '{source}'. Use 'local_authentic', 'patentsview', 'hupd', or 'ccdv'.")


def compute_graded_ndcg_at_k(ranked_ids: List[str], graded_rels: Dict[str, int], k: int = 10) -> float:
    """Compute graded nDCG@K using exponential gains (2^rel - 1) over human 0-3 judgments."""
    if not graded_rels:
        return 0.0
    k_eval = min(k, len(ranked_ids))
    dcg = 0.0
    for idx in range(k_eval):
        rel = max(0, int(graded_rels.get(str(ranked_ids[idx]), 0)))
        if rel > 0:
            dcg += (2 ** rel - 1) / np.log2(idx + 2)

    ideal_rels = sorted((max(0, int(r)) for r in graded_rels.values() if int(r) > 0), reverse=True)[:k]
    idcg = sum((2 ** r - 1) / np.log2(i + 2) for i, r in enumerate(ideal_rels))
    return float(dcg / idcg) if idcg > 0 else 0.0


def load_human_qrels(qrels_path: str = "data/human_qrels_real_benchmark.json") -> Dict:
    """Load human-reviewed graded relevance store, validating structure."""
    if not os.path.exists(qrels_path):
        return {
            "schema_version": "1.0",
            "relevance_scale": RELEVANCE_GRADE_LABELS,
            "is_synthetic": False,
            "judgments": [],
        }
    with open(qrels_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "judgments" not in data or not isinstance(data["judgments"], list):
        raise ValueError(f"Malformed human qrels file at {qrels_path}: missing 'judgments' list.")
    return data


VALID_REVIEW_STATUSES = (
    "curated_pending_independent_review",
    "human_reviewed",
    "adjudicated_consensus",
)

RESERVED_NON_INDEPENDENT_IDS = {
    "curated_baseline_annotator",
    "curated_annotator",
    "auto_curated",
    "synthetic",
    "programmatic",
}


def save_human_qrel_judgment(
    query_id: str,
    patent_id: str,
    relevance_grade: int,
    reviewer_id: str,
    rationale: str = "",
    review_status: str = "human_reviewed",
    qrels_path: str = "data/human_qrels_real_benchmark.json",
) -> Dict:
    """Upsert a graded relevance judgment (0-3) into the persistent JSON store with strict status validation."""
    if isinstance(relevance_grade, bool) or (isinstance(relevance_grade, float) and not relevance_grade.is_integer()):
        raise ValueError(f"relevance_grade must be an integer in {{0, 1, 2, 3}}, got {relevance_grade!r}")
    grade = int(relevance_grade)
    if grade not in (0, 1, 2, 3):
        raise ValueError(f"relevance_grade must be in {{0, 1, 2, 3}}, got {grade}")

    reviewer = str(reviewer_id or "").strip()
    if not reviewer:
        raise ValueError("reviewer_id must be non-empty for relevance judgments.")

    norm_status = str(review_status or "").strip().lower()
    if norm_status not in VALID_REVIEW_STATUSES:
        raise ValueError(f"Invalid review_status '{review_status}'. Expected one of {VALID_REVIEW_STATUSES}.")
    if norm_status == "human_reviewed" and reviewer.lower() in RESERVED_NON_INDEPENDENT_IDS:
        raise ValueError(f"Reserved non-independent reviewer_id '{reviewer}' cannot be marked as 'human_reviewed'.")

    store = load_human_qrels(qrels_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    entry = {
        "query_id": str(query_id).strip(),
        "patent_id": str(patent_id).strip(),
        "relevance_grade": grade,
        "reviewer_id": reviewer,
        "review_status": norm_status,
        "rationale": str(rationale or "").strip(),
        "reviewed_at_utc": now_iso,
    }

    updated = False
    for i, existing in enumerate(store["judgments"]):
        if (
            existing.get("query_id") == entry["query_id"]
            and existing.get("patent_id") == entry["patent_id"]
            and existing.get("reviewer_id") == entry["reviewer_id"]
        ):
            store["judgments"][i] = entry
            updated = True
            break
    if not updated:
        store["judgments"].append(entry)

    os.makedirs(os.path.dirname(qrels_path) or ".", exist_ok=True)
    with open(qrels_path, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=2)
    return entry


def verify_human_qrels_integrity(
    qrels_path: str = "data/human_qrels_real_benchmark.json",
    corpus_csv: Optional[str] = None,
) -> Dict:
    """Audit qrels provenance: rejects synthetic/programmatic labels and checks corpus ID overlap."""
    store = load_human_qrels(qrels_path)
    judgments = store.get("judgments", [])
    corpus_ids = None
    corpus_is_synthetic = False
    if corpus_csv and os.path.exists(corpus_csv):
        df = pd.read_csv(corpus_csv)
        corpus_ids = set(df["patent_id"].astype(str))
        if "is_synthetic" in df.columns:
            corpus_is_synthetic = bool(df["is_synthetic"].astype(str).str.lower().isin(["true", "1"]).any())

    human_reviewed_count = 0
    adjudicated_count = 0
    curated_pending_count = 0
    invalid_synthetic_count = 0
    missing_from_corpus = 0
    independent_human_reviewers = set()

    for j in judgments:
        status = str(j.get("review_status", "")).strip().lower()
        rev_id = str(j.get("reviewer_id", "")).strip()
        is_curated_id = rev_id.lower() in ("curated_baseline_annotator", "curated_annotator", "auto_curated")
        if "synthetic" in status or "programmatic" in status:
            invalid_synthetic_count += 1
        elif status == "adjudicated_consensus":
            adjudicated_count += 1
        elif status == "human_reviewed" and not is_curated_id:
            human_reviewed_count += 1
            if rev_id:
                independent_human_reviewers.add(rev_id)
        else:
            curated_pending_count += 1
        if corpus_ids is not None and str(j.get("patent_id")) not in corpus_ids:
            missing_from_corpus += 1

    if corpus_is_synthetic or invalid_synthetic_count > 0:
        grade_status = "SYNTHETIC_DEMONSTRATION_ONLY"
    elif missing_from_corpus > 0 or len(judgments) == 0:
        grade_status = "INCOMPLETE_OR_INVALID_CORPUS_LINKS"
    elif len(independent_human_reviewers) >= 2 and human_reviewed_count > 0:
        grade_status = "VERIFIED_INDEPENDENT_DUAL_HUMAN_REVIEWED"
    elif len(independent_human_reviewers) == 1 and human_reviewed_count > 0:
        grade_status = "PARTIALLY_HUMAN_REVIEWED_SINGLE_ANNOTATOR"
    else:
        grade_status = "CURATED_REAL_CORPUS_PENDING_INDEPENDENT_REVIEW"

    return {
        "total_judgments": len(judgments),
        "unique_queries": len({j["query_id"] for j in judgments}),
        "unique_reviewers": sorted({str(j.get("reviewer_id", "")) for j in judgments if j.get("reviewer_id")}),
        "independent_human_reviewers": sorted(independent_human_reviewers),
        "human_reviewed_count": human_reviewed_count,
        "adjudicated_consensus_count": adjudicated_count,
        "curated_pending_verification_count": curated_pending_count,
        "invalid_synthetic_count": invalid_synthetic_count,
        "missing_from_corpus": missing_from_corpus,
        "corpus_is_synthetic": corpus_is_synthetic,
        "benchmark_grade_status": grade_status,
    }


def compute_inter_annotator_kappa(
    qrels_path: str = "data/human_qrels_real_benchmark.json",
    reviewer_a: Optional[str] = None,
    reviewer_b: Optional[str] = None,
    human_reviewed_only: bool = True,
) -> Dict:
    """Compute Cohen's kappa agreement on (query_id, patent_id) pairs judged by two independent reviewers."""
    store = load_human_qrels(qrels_path)
    by_rev: Dict[str, Dict[Tuple[str, str], int]] = {}
    for j in store.get("judgments", []):
        status = str(j.get("review_status", "")).strip().lower()
        rev = str(j.get("reviewer_id", "")).strip()
        if not rev:
            continue
        if human_reviewed_only and (status != "human_reviewed" or rev.lower() == "curated_baseline_annotator"):
            continue
        by_rev.setdefault(rev, {})[(j["query_id"], j["patent_id"])] = int(j["relevance_grade"])

    reviewers = sorted(by_rev.keys())
    if reviewer_a is None or reviewer_b is None:
        if len(reviewers) < 2:
            return {"status": "pending_independent_annotations", "reviewers": reviewers, "n_shared_pairs": 0, "kappa": None}
        reviewer_a, reviewer_b = reviewers[0], reviewers[1]

    if str(reviewer_a).strip().lower() == str(reviewer_b).strip().lower():
        raise ValueError("Independent double-review requires two distinct reviewer_ids.")

    shared = sorted(set(by_rev.get(reviewer_a, {}).keys()).intersection(by_rev.get(reviewer_b, {}).keys()))
    if len(shared) < 2:
        return {
            "status": "pending_overlapping_independent_annotations",
            "reviewers": [reviewer_a, reviewer_b],
            "n_shared_pairs": len(shared),
            "kappa": None,
        }

    vec_a = [by_rev[reviewer_a][k] for k in shared]
    vec_b = [by_rev[reviewer_b][k] for k in shared]
    if len(set(vec_a)) < 2 and len(set(vec_b)) < 2 and vec_a == vec_b:
        kappa = 1.0
    else:
        kappa = round(float(cohen_kappa_score(vec_a, vec_b)), 4)

    exact_agree = round(float(np.mean([a == b for a, b in zip(vec_a, vec_b)])), 4)
    return {
        "status": "ok",
        "reviewers": [reviewer_a, reviewer_b],
        "n_shared_pairs": len(shared),
        "exact_agreement": exact_agree,
        "kappa": kappa,
    }


def merge_real_queries_with_qrels(
    queries_path: str = "data/real_benchmark_queries.json",
    qrels_path: str = "data/human_qrels_real_benchmark.json",
    min_relevant_grade: int = 2,
) -> List[Dict]:
    """Attach graded and binary relevant_ids from human qrels onto real benchmark queries."""
    if not os.path.exists(queries_path):
        raise FileNotFoundError(f"Real benchmark queries file not found: {queries_path}")
    with open(queries_path, "r", encoding="utf-8") as f:
        queries = json.load(f)

    store = load_human_qrels(qrels_path)
    by_q: Dict[str, Dict[str, List[int]]] = {}
    for j in store.get("judgments", []):
        qid = str(j["query_id"])
        pid = str(j["patent_id"])
        by_q.setdefault(qid, {}).setdefault(pid, []).append(int(j["relevance_grade"]))

    enriched: List[Dict] = []
    for q in queries:
        qid = str(q["query_id"])
        pid_grades = by_q.get(qid, {})
        # Aggregate dual-reviewer scores conservatively via median/mean rounded
        graded_map = {
            pid: int(round(float(np.mean(grades))))
            for pid, grades in pid_grades.items()
        }
        rel_ids = sorted([pid for pid, g in graded_map.items() if g >= min_relevant_grade])
        q_copy = dict(q)
        q_copy["graded_relevance"] = graded_map
        q_copy["relevant_ids"] = rel_ids
        enriched.append(q_copy)
    return enriched
