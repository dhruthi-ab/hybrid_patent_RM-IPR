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
from typing import Dict, List, Optional, Tuple

import pandas as pd

from real_benchmark import (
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
) -> Dict:
    """Create blinded, randomized annotation CSV sheets for independent human patent examiners."""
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
            grade = int(float(raw_grade))
        except ValueError as exc:
            raise ValueError(f"Row {idx}: invalid relevance_grade_0_to_3 '{raw_grade}' (expected 0-3).") from exc

        rev_id = str(row.get("reviewer_id", "")).strip() or str(default_reviewer_id or "").strip()
        if not rev_id:
            raise ValueError(f"Row {idx}: reviewer_id is required for human-reviewed import.")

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
