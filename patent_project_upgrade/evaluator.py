"""Evaluation with explicit separation of validation and held-out test data.

Expected JSON list item:
{
  "query_id": "...", "query": "...", "relevant_ids": ["..."],
  "split": "test", "verification_status": "expert_verified"
}
The evaluator refuses legacy/unverified judgments by default. The return value
remains (summary_df, sweep_df) for compatibility with the Streamlit application.
"""
from __future__ import annotations
import json, os
from typing import List
import numpy as np
import pandas as pd
from scipy import stats
from search_engine import patent_tokenize

def compute_average_precision(ranked_ids: List[str], relevant_set: set) -> float:
    if not relevant_set: return 0.0
    hits, total = 0, 0.0
    for rank, doc_id in enumerate(ranked_ids, 1):
        if doc_id in relevant_set:
            hits += 1
            total += hits / rank
    return total / len(relevant_set)

def compute_reciprocal_rank(ranked_ids: List[str], relevant_set: set) -> float:
    for rank, doc_id in enumerate(ranked_ids, 1):
        if doc_id in relevant_set: return 1.0 / rank
    return 0.0

def compute_ndcg_at_k(ranked_ids: List[str], relevant_set: set, k=10) -> float:
    dcg = sum((1.0 / np.log2(i + 2)) for i, doc in enumerate(ranked_ids[:k]) if doc in relevant_set)
    ideal_n = min(k, len(relevant_set))
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_n))
    return float(dcg / idcg) if idcg else 0.0

def _validate_queries(queries, split, allow_unverified):
    selected = [q for q in queries if q.get("split") == split]
    if not selected:
        raise ValueError(f"No queries with split='{split}'. Do not evaluate on legacy generated labels.")
    if not allow_unverified:
        bad = [q.get("query_id", "<unknown>") for q in selected
               if q.get("verification_status") != "expert_verified"]
        if bad:
            raise ValueError(
                f"{len(bad)} {split} queries are not expert_verified. "
                "Create independently reviewed judgments before reporting metrics."
            )
    for q in selected:
        if not str(q.get("query", "")).strip() or not q.get("relevant_ids"):
            raise ValueError(f"Invalid query record: {q.get('query_id')}")
        if len(q["relevant_ids"]) != len(set(q["relevant_ids"])):
            raise ValueError(f"Duplicate relevant IDs in {q.get('query_id')}")
    return selected

def evaluate_engine_benchmarks(search_engine, benchmark_queries_path="data/benchmark_queries.json",
                               split="test", allow_unverified=False):
    if not os.path.exists(benchmark_queries_path):
        raise FileNotFoundError(benchmark_queries_path)
    queries = json.loads(open(benchmark_queries_path, encoding="utf-8").read())
    queries = _validate_queries(queries, split, allow_unverified)
    modes = [
        ("BM25 (Lexical Only)", "lexical_only", 1.0),
        ("SBERT (Semantic Only)", "semantic_only", 0.0),
        ("Hybrid Fusion (a=0.5)", "hybrid_weighted", 0.5),
        ("Hybrid RRF (k=60)", "hybrid_rrf", 0.5),
        ("Neural Cross-Encoder Re-Ranker", "neural_rerank", 0.5),
    ]
    # VMRR cohort uses the same patent tokenizer as retrieval.
    mismatch_by_query = {}
    for q in queries:
        qt = set(patent_tokenize(q["query"]))
        mismatched = set()
        for rid in q["relevant_ids"]:
            rows = search_engine.patents[search_engine.patents["patent_id"].astype(str) == str(rid)]
            if not rows.empty and not qt.intersection(set(patent_tokenize(rows.iloc[0]["text"]))):
                mismatched.add(rid)
        mismatch_by_query[q["query"]] = mismatched

    results, per_query = [], {}
    for label, mode, weight in modes:
        aps, rrs, p5, p10, r5, r10, ndcg5, ndcg10 = [], [], [], [], [], [], [], []
        mismatch_total = mismatch_found = 0
        for q in queries:
            rel = set(map(str, q["relevant_ids"]))
            found, _ = search_engine.search(q["query"], top_k=20, lexical_weight=weight, mode=mode)
            ranked = found["patent_id"].astype(str).tolist() if not found.empty else []
            aps.append(compute_average_precision(ranked, rel))
            rrs.append(compute_reciprocal_rank(ranked, rel))
            p5.append(len(set(ranked[:5]) & rel) / 5)
            p10.append(len(set(ranked[:10]) & rel) / 10)
            r5.append(len(set(ranked[:5]) & rel) / max(1, len(rel)))
            r10.append(len(set(ranked[:10]) & rel) / max(1, len(rel)))
            ndcg5.append(compute_ndcg_at_k(ranked, rel, 5))
            ndcg10.append(compute_ndcg_at_k(ranked, rel, 10))
            mismatch = mismatch_by_query[q["query"]]
            mismatch_total += len(mismatch)
            mismatch_found += len(set(ranked[:10]) & mismatch)
        per_query[label] = aps
        results.append({
            "Method": label, "MAP": float(np.mean(aps)), "MRR": float(np.mean(rrs)),
            "P@5": float(np.mean(p5)), "P@10": float(np.mean(p10)),
            "Recall@5": float(np.mean(r5)), "Recall@10": float(np.mean(r10)),
            "nDCG@5": float(np.mean(ndcg5)), "nDCG@10": float(np.mean(ndcg10)),
            "VMRR@10 (%)": 100.0 * mismatch_found / mismatch_total if mismatch_total else np.nan,
            "N_queries": len(queries),
        })
    baseline = per_query["BM25 (Lexical Only)"]
    for row in results:
        label = row["Method"]
        if label == "BM25 (Lexical Only)":
            row["p-value (vs BM25)"] = "Baseline"
            continue
        diffs = np.asarray(per_query[label]) - np.asarray(baseline)
        nonzero = diffs[diffs != 0]
        # Do not substitute a t-test for an underpowered/non-applicable Wilcoxon test.
        if len(diffs) < 10 or len(nonzero) < 5:
            row["p-value (vs BM25)"] = "Not reported (insufficient paired queries)"
        else:
            p = float(stats.wilcoxon(diffs, zero_method="wilcox").pvalue)
            row["p-value (vs BM25)"] = f"{p:.4g}" + (" *" if p < 0.05 else " (n.s.)")
    summary = pd.DataFrame(results).set_index("Method").round(4)

    # This is a VALIDATION-only sweep, never a test-set tuning operation.
    # On test split, return empty sweep to avoid tuning on the held-out set.
    sweep_rows = []
    if split == "validation":
        for alpha in np.round(np.arange(0, 1.01, 0.1), 2):
            aps = []
            for q in queries:
                res, _ = search_engine.search(q["query"], top_k=20,
                    lexical_weight=float(alpha), mode="hybrid_weighted")
                ranked = res["patent_id"].astype(str).tolist() if not res.empty else []
                aps.append(compute_average_precision(ranked, set(map(str, q["relevant_ids"]))))
            sweep_rows.append({"Alpha": float(alpha), "MAP": float(np.mean(aps))})
    return summary, pd.DataFrame(sweep_rows, columns=["Alpha", "MAP"])
