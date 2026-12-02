"""Independent Patent Relevance Annotation & Dual-Reviewer Adjudication Workflow (Validation Task 1).

Provides:
1. Blinded candidate pooling (`export_blind_annotation_pack`) combining top BM25 and Dense SBERT
   candidates per query, shuffling order, and stripping all scores/prior labels.
2. Reviewer CSV ingestion & validation (`import_reviewer_csv`).
3. Dual-reviewer consensus adjudication & disagreement reporting (`adjudicate_dual_reviewers`)
   computing Cohen's kappa and promoting verified human-reviewed judgments to `human_qrels_real_benchmark.json`.
"""

import json
import os
import random
import re
from typing import Dict, List, Optional, Tuple

import pandas as pd

from real_benchmark import (
    RESERVED_NON_INDEPENDENT_IDS,
    compute_inter_annotator_kappa,
    save_human_qrel_judgment,
    verify_human_qrels_integrity,
)
from search_engine import HybridPatentSearch


def export_blind_annotation_pack(
    csv_path: str = "data/patents_authentic_ccdv.csv",
    queries_path: str = "data/real_benchmark_queries.json",
    out_csv_paths: Optional[List[str]] = None,
    pool_per_retriever: int = 8,
    max_candidates_per_query: int = 12,
    seed: int = 42,
    overwrite_existing: bool = False,
) -> Dict:
    """Create blinded, randomized annotation CSV sheets, preserving existing files unless overwrite_existing=True."""
    if out_csv_paths is None:
        out_csv_paths = [
            "data/annotation_blind_pack_reviewer_1.csv",
            "data/annotation_blind_pack_reviewer_2.csv",
        ]
    if not overwrite_existing and all(os.path.exists(p) for p in out_csv_paths):
        first_df = pd.read_csv(out_csv_paths[0], dtype=str, keep_default_na=False)
        return {
            "queries_covered": int(first_df["query_id"].nunique()) if "query_id" in first_df.columns else 0,
            "total_blinded_pairs": int(len(first_df)),
            "output_files": out_csv_paths,
            "preserved_existing_files": True,
            "identical_pair_set_guaranteed": verify_identical_blind_packs(out_csv_paths[0], out_csv_paths[1])["identical"]
            if len(out_csv_paths) >= 2 else True,
            "grading_rubric": {
                "0": "Not Relevant",
                "1": "Marginally Related",
                "2": "Relevant Prior Art",
                "3": "Highly Relevant / Anticipatory",
            },
        }
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Authentic patent corpus not found: {csv_path}")
    if not os.path.exists(queries_path):
        raise FileNotFoundError(f"Real benchmark queries not found: {queries_path}")

    if out_csv_paths is None:
        out_csv_paths = [
            "data/annotation_blind_pack_reviewer_1.csv",
            "data/annotation_blind_pack_reviewer_2.csv",
        ]

    with open(queries_path, "r", encoding="utf-8") as f:
        queries = json.load(f)

    engine = HybridPatentSearch(csv_path=csv_path, enable_cross_encoder=False)
    base_rows: List[Dict] = []

    for q in queries:
        qid = str(q["query_id"])
        q_text = str(q["query"])
        bm25_df, _ = engine.search(q_text, top_k=pool_per_retriever, mode="lexical_only", deduplicate_families=False)
        sem_df, _ = engine.search(q_text, top_k=pool_per_retriever, mode="semantic_only", deduplicate_families=False)

        pooled: Dict[str, Dict] = {}
        for df_src in (bm25_df, sem_df):
            if df_src is None or df_src.empty:
                continue
            for _, rec in df_src.iterrows():
                pid = str(rec["patent_id"])
                if pid not in pooled:
                    pooled[pid] = {
                        "query_id": qid,
                        "domain": q.get("domain", ""),
                        "query_text": q_text,
                        "patent_id": pid,
                        "ipc_section": str(rec.get("ipc_section", "")),
                        "patent_title": str(rec.get("title", "")),
                        "patent_abstract": str(rec.get("abstract", "")),
                        "patent_claims": str(rec.get("claims", "")),
                        "relevance_grade_0_to_3": "",
                        "reviewer_id": "",
                        "rationale": "",
                    }

        base_rows.extend(list(pooled.values())[:max_candidates_per_query])

    for idx_out, out_p in enumerate(out_csv_paths):
        # Independent random presentation order per reviewer while keeping identical pair set
        rng_rev = random.Random(int(seed) + idx_out * 101)
        shuffled_rows: List[Dict] = []
        by_q: Dict[str, List[Dict]] = {}
        for r in base_rows:
            by_q.setdefault(r["query_id"], []).append(dict(r))
        for qid_k in by_q:
            q_items = by_q[qid_k]
            rng_rev.shuffle(q_items)
            shuffled_rows.extend(q_items)
        os.makedirs(os.path.dirname(out_p) or ".", exist_ok=True)
        pd.DataFrame(shuffled_rows).to_csv(out_p, index=False)

    return {
        "queries_covered": len(queries),
        "total_blinded_pairs": len(base_rows),
        "output_files": out_csv_paths,
        "identical_pair_set_guaranteed": True,
        "grading_rubric": {
            "0": "Not Relevant",
            "1": "Marginally Related",
            "2": "Relevant Prior Art",
            "3": "Highly Relevant / Anticipatory",
        },
    }


def verify_identical_blind_packs(pack_a_csv: str, pack_b_csv: str) -> Dict:
    """Verify two reviewer annotation sheets contain the exact same (query_id, patent_id) pair set."""
    df_a = pd.read_csv(pack_a_csv, dtype=str, keep_default_na=False)
    df_b = pd.read_csv(pack_b_csv, dtype=str, keep_default_na=False)
    set_a = {(str(r["query_id"]).strip(), str(r["patent_id"]).strip()) for _, r in df_a.iterrows()}
    set_b = {(str(r["query_id"]).strip(), str(r["patent_id"]).strip()) for _, r in df_b.iterrows()}
    only_a = sorted(set_a - set_b)
    only_b = sorted(set_b - set_a)
    return {
        "identical": len(only_a) == 0 and len(only_b) == 0 and len(set_a) > 0,
        "count_a": len(set_a),
        "count_b": len(set_b),
        "only_in_a": only_a,
        "only_in_b": only_b,
    }


def validate_reviewer_grade(raw_grade: str) -> int:
    """Strictly validate that raw_grade is an integer string in {'0', '1', '2', '3'}."""
    clean = str(raw_grade or "").strip()
    if not re.fullmatch(r"[0-3]", clean):
        raise ValueError(f"Invalid relevance_grade_0_to_3 '{raw_grade}': must be integer 0, 1, 2, or 3.")
    return int(clean)


def validate_reviewer_id(raw_reviewer_id: str) -> str:
    """Validate non-empty independent human reviewer identifier (rejecting curated/synthetic placeholders)."""
    rev = str(raw_reviewer_id or "").strip()
    if not rev:
        raise ValueError("reviewer_id must be non-empty.")
    if rev.lower() in RESERVED_NON_INDEPENDENT_IDS:
        raise ValueError(f"reviewer_id '{rev}' is reserved for non-independent/curated baselines.")
    return rev


def import_reviewer_csv(
    completed_csv_path: str,
    default_reviewer_id: Optional[str] = None,
    qrels_path: str = "data/human_qrels_real_benchmark.json",
) -> Dict:
    """Validate and persist human-reviewed annotations from a completed annotation CSV."""
    if not os.path.exists(completed_csv_path):
        raise FileNotFoundError(f"Completed annotation CSV not found: {completed_csv_path}")

    df = pd.read_csv(completed_csv_path, dtype=str, keep_default_na=False)
    imported = 0
    skipped_blank = 0

    for idx, row in df.iterrows():
        raw_grade = str(row.get("relevance_grade_0_to_3", "")).strip()
        if raw_grade == "":
            skipped_blank += 1
            continue
        try:
            grade = validate_reviewer_grade(raw_grade)
            rev_id = validate_reviewer_id(str(row.get("reviewer_id", "")).strip() or str(default_reviewer_id or "").strip())
        except ValueError as exc:
            raise ValueError(f"Row {idx}: {exc}") from exc

        save_human_qrel_judgment(
            query_id=str(row["query_id"]).strip(),
            patent_id=str(row["patent_id"]).strip(),
            relevance_grade=grade,
            reviewer_id=rev_id,
            rationale=str(row.get("rationale", "")).strip(),
            review_status="human_reviewed",
            qrels_path=qrels_path,
        )
        imported += 1

    return {
        "source_csv": completed_csv_path,
        "imported_judgments": imported,
        "skipped_unannotated_rows": skipped_blank,
        "qrels_path": qrels_path,
    }


def validate_independent_double_review(
    pack_a_csv: str = "data/annotation_blind_pack_reviewer_1.csv",
    pack_b_csv: str = "data/annotation_blind_pack_reviewer_2.csv",
    qrels_path: str = "data/human_qrels_real_benchmark.json",
    corpus_csv: str = "data/patents_authentic_ccdv.csv",
) -> Dict:
    """Validate dual-reviewer blind packs, independent reviewer IDs, overlap, and pending vs completed status."""
    pack_check = verify_identical_blind_packs(pack_a_csv, pack_b_csv)
    df_a = pd.read_csv(pack_a_csv, dtype=str, keep_default_na=False)
    df_b = pd.read_csv(pack_b_csv, dtype=str, keep_default_na=False)

    filled_a = df_a[df_a["relevance_grade_0_to_3"].str.strip() != ""]
    filled_b = df_b[df_b["relevance_grade_0_to_3"].str.strip() != ""]

    for idx, r in filled_a.iterrows():
        validate_reviewer_grade(r["relevance_grade_0_to_3"])
        validate_reviewer_id(r["reviewer_id"])
    for idx, r in filled_b.iterrows():
        validate_reviewer_grade(r["relevance_grade_0_to_3"])
        validate_reviewer_id(r["reviewer_id"])

    revs_a = {r["reviewer_id"].strip() for _, r in filled_a.iterrows() if r["reviewer_id"].strip()}
    revs_b = {r["reviewer_id"].strip() for _, r in filled_b.iterrows() if r["reviewer_id"].strip()}
    if revs_a and revs_b and {x.lower() for x in revs_a}.intersection({x.lower() for x in revs_b}):
        raise ValueError(f"Double-review requires distinct independent reviewer_ids; found overlap: {revs_a & revs_b}")

    qrels_integrity = verify_human_qrels_integrity(qrels_path=qrels_path, corpus_csv=corpus_csv)
    kappa_info = compute_inter_annotator_kappa(qrels_path=qrels_path, human_reviewed_only=True)

    return {
        "identical_pair_set": pack_check["identical"],
        "total_pairs_per_sheet": pack_check["count_a"],
        "reviewer_1_completed": int(len(filled_a)),
        "reviewer_2_completed": int(len(filled_b)),
        "reviewer_1_ids": sorted(revs_a),
        "reviewer_2_ids": sorted(revs_b),
        "kappa_status": kappa_info.get("status"),
        "cohens_kappa": kappa_info.get("kappa"),
        "qrels_integrity": qrels_integrity,
        "double_review_status": (
            "COMPLETED_DOUBLE_REVIEW"
            if (pack_check["identical"] and len(filled_a) == pack_check["count_a"] and len(filled_b) == pack_check["count_b"] and kappa_info.get("kappa") is not None)
            else "PENDING_INDEPENDENT_HUMAN_COMPLETION"
        ),
    }


def adjudicate_dual_reviewers(
    reviewer_a: str,
    reviewer_b: str,
    qrels_path: str = "data/human_qrels_real_benchmark.json",
    corpus_csv: str = "data/patents_authentic_ccdv.csv",
    report_out_path: str = "data/annotation_adjudication_report.json",
) -> Dict:
    """Compute dual-reviewer agreement, flag disagreements, and audit human-reviewed corpus status."""
    with open(qrels_path, "r", encoding="utf-8") as f:
        store = json.load(f)

    by_rev: Dict[str, Dict[Tuple[str, str], Dict]] = {reviewer_a: {}, reviewer_b: {}}
    for j in store.get("judgments", []):
        rev = str(j.get("reviewer_id", "")).strip()
        if rev in by_rev:
            by_rev[rev][(str(j["query_id"]), str(j["patent_id"]))] = j

    shared_keys = sorted(set(by_rev[reviewer_a].keys()).intersection(by_rev[reviewer_b].keys()))
    disagreements: List[Dict] = []
    exact_matches = 0
    binary_matches = 0

    for qid, pid in shared_keys:
        ga = int(by_rev[reviewer_a][(qid, pid)]["relevance_grade"])
        gb = int(by_rev[reviewer_b][(qid, pid)]["relevance_grade"])
        if ga == gb:
            exact_matches += 1
        else:
            disagreements.append({
                "query_id": qid,
                "patent_id": pid,
                f"{reviewer_a}_grade": ga,
                f"{reviewer_b}_grade": gb,
                "abs_diff": abs(ga - gb),
                f"{reviewer_a}_rationale": by_rev[reviewer_a][(qid, pid)].get("rationale", ""),
                f"{reviewer_b}_rationale": by_rev[reviewer_b][(qid, pid)].get("rationale", ""),
            })
        if (ga >= 2) == (gb >= 2):
            binary_matches += 1

    kappa = compute_inter_annotator_kappa(qrels_path, reviewer_a=reviewer_a, reviewer_b=reviewer_b)
    integrity = verify_human_qrels_integrity(qrels_path=qrels_path, corpus_csv=corpus_csv)

    report = {
        "reviewer_a": reviewer_a,
        "reviewer_b": reviewer_b,
        "shared_pairs": len(shared_keys),
        "exact_agreement": round(exact_matches / max(1, len(shared_keys)), 4) if shared_keys else None,
        "binary_relevant_agreement": round(binary_matches / max(1, len(shared_keys)), 4) if shared_keys else None,
        "cohens_kappa": kappa.get("kappa"),
        "disagreement_count": len(disagreements),
        "disagreements": disagreements,
        "qrels_integrity": integrity,
    }
    os.makedirs(os.path.dirname(report_out_path) or ".", exist_ok=True)
    with open(report_out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def resolve_adjudicated_judgments(
    resolutions: List[Dict],
    adjudicator_id: str = "senior_adjudicator",
    qrels_path: str = "data/human_qrels_real_benchmark.json",
) -> Dict:
    """Persist consensus adjudication grades for dual-reviewer disagreement pairs."""
    saved = 0
    for item in resolutions:
        save_human_qrel_judgment(
            query_id=str(item["query_id"]).strip(),
            patent_id=str(item["patent_id"]).strip(),
            relevance_grade=int(item["final_grade"]),
            reviewer_id=adjudicator_id,
            rationale=str(item.get("adjudication_rationale", "")).strip(),
            review_status="adjudicated_consensus",
            qrels_path=qrels_path,
        )
        saved += 1
    return {"adjudicated_pairs_saved": saved, "adjudicator_id": adjudicator_id, "qrels_path": qrels_path}
