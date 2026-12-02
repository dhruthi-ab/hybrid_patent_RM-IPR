"""Comprehensive Evaluation Studio for Patent Retrieval Performance & Statistical Benchmarking.

Evaluates standardized retrieval baselines and research experiments on IDENTICAL datasets and queries:
1. Okapi BM25 (Lexical Baseline)
2. SBERT (Dense Semantic Baseline)
3. Hybrid Convex Combination (alpha tuned strictly on validation/dev split; reported on unseen test split)
4. Hybrid Reciprocal Rank Fusion (RRF, configurable k and weights)
5. Section-Aware Multi-Field Hybrid Retrieval (Title, Abstract, Description, Claims)
6. Two-Stage Neural Cross-Encoder Re-Ranking (before vs after)
7. Query Refinement Impact (before vs after intelligent query expansion)
8. General SBERT vs Patent-Specific / Domain-Adapted Embeddings
9. Cross-Domain Generalization (Seen vs Unseen CPC Technology Categories)

Key Safeguards:
- Enforces separate development/validation (`val`) tuning and unseen `test` evaluation with family-overlap auditing.
- Transparently reports benchmark provenance (distinguishing synthetic demonstration data from verified records).
- Computes paired Wilcoxon signed-rank and paired t-test diagnostics with explicit fallback reporting.
"""

import json
import os
import time
from typing import Callable, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    plt = None
    HAS_MATPLOTLIB = False

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

from query_analyzer import refine_query_for_benchmark
from real_benchmark import (
    compute_graded_ndcg_at_k,
    compute_inter_annotator_kappa,
    merge_real_queries_with_qrels,
    verify_human_qrels_integrity,
)
from reproducibility import compute_bootstrap_ci, compute_paired_bootstrap_ci
from search_engine import DEFAULT_SECTION_WEIGHTS, HybridPatentSearch


def compute_average_precision(ranked_ids: List[str], relevant_set: set) -> float:
    """Compute Average Precision (AP) for a ranked list."""
    if not relevant_set:
        return 0.0
    hits = 0
    sum_precisions = 0.0
    for idx, doc_id in enumerate(ranked_ids):
        if doc_id in relevant_set:
            hits += 1
            sum_precisions += hits / (idx + 1)
    return sum_precisions / len(relevant_set)


def compute_reciprocal_rank(ranked_ids: List[str], relevant_set: set) -> float:
    """Compute Reciprocal Rank (RR) of the first relevant document."""
    for idx, doc_id in enumerate(ranked_ids):
        if doc_id in relevant_set:
            return 1.0 / (idx + 1)
    return 0.0


def compute_ndcg_at_k(ranked_ids: List[str], relevant_set: set, k: int = 10) -> float:
    """Compute Normalized Discounted Cumulative Gain (nDCG@K)."""
    k_eval = min(k, len(ranked_ids))
    dcg = 0.0
    for i in range(k_eval):
        rel = 1.0 if ranked_ids[i] in relevant_set else 0.0
        dcg += rel / np.log2(i + 2)

    ideal_hits = min(k, len(relevant_set))
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return float(dcg / idcg) if idcg > 0 else 0.0


def compute_paired_significance(vec_a: List[float], vec_b: List[float]) -> Dict:
    """Compute paired Wilcoxon signed-rank and paired t-test with explicit fallback diagnostics."""
    arr_a = np.asarray(vec_a, dtype=np.float64)
    arr_b = np.asarray(vec_b, dtype=np.float64)
    if len(arr_a) != len(arr_b):
        raise ValueError(f"Paired vectors must have equal length, got {len(arr_a)} and {len(arr_b)}")

    n_total = len(arr_a)
    diff = arr_a - arr_b
    delta_mean = float(np.mean(diff)) if n_total else 0.0
    n_nonzero = int(np.sum(np.abs(diff) > 1e-12))

    if n_total < 2:
        return {
            "delta_map": round(delta_mean, 4),
            "wilcoxon_p": None,
            "ttest_p": None,
            "cohens_d": 0.0,
            "n_queries": n_total,
            "n_nonzero": n_nonzero,
            "test_status": "insufficient_samples",
            "label": "N/A (n<2)",
        }

    if n_nonzero == 0:
        return {
            "delta_map": 0.0,
            "wilcoxon_p": 1.0,
            "ttest_p": 1.0,
            "cohens_d": 0.0,
            "n_queries": n_total,
            "n_nonzero": 0,
            "test_status": "identical_vectors",
            "label": "1.000 (identical)",
        }

    diff_std = float(np.std(diff, ddof=1))
    cohens_d = float(delta_mean / diff_std) if diff_std > 1e-12 else 0.0

    w_p: Optional[float] = None
    w_err = None
    try:
        w_res = wilcoxon(arr_a, arr_b, zero_method="wilcox", alternative="two-sided")
        if not np.isnan(w_res.pvalue):
            w_p = float(w_res.pvalue)
    except Exception as exc:
        w_err = str(exc)

    t_p: Optional[float] = None
    if diff_std > 1e-12:
        try:
            t_res = ttest_rel(arr_a, arr_b)
            if not np.isnan(t_res.pvalue):
                t_p = float(t_res.pvalue)
        except Exception:
            t_p = None

    if w_p is not None:
        primary_p = w_p
        test_status = "wilcoxon_low_power" if n_nonzero < 10 else "wilcoxon_ok"
        suffix_note = " [low-n]" if n_nonzero < 10 else ""
    elif t_p is not None:
        primary_p = t_p
        test_status = f"fallback_ttest ({w_err or 'wilcoxon_unavailable'})"
        suffix_note = " [t-test fallback]"
    else:
        return {
            "delta_map": round(delta_mean, 4),
            "wilcoxon_p": None,
            "ttest_p": None,
            "cohens_d": round(cohens_d, 4),
            "n_queries": n_total,
            "n_nonzero": n_nonzero,
            "test_status": "tests_unavailable",
            "label": "N/A (degenerate variance)",
        }

    if primary_p < 0.01:
        sig = " (p<0.01**)"
    elif primary_p < 0.05:
        sig = " (p<0.05*)"
    else:
        sig = " (ns)"

    return {
        "delta_map": round(delta_mean, 4),
        "wilcoxon_p": w_p if w_p is not None else primary_p,
        "ttest_p": t_p if t_p is not None else primary_p,
        "cohens_d": round(cohens_d, 4),
        "n_queries": n_total,
        "n_nonzero": n_nonzero,
        "test_status": test_status,
        "label": f"{primary_p:.3e}{sig}{suffix_note}",
    }


def audit_benchmark_provenance(
    search_engine: HybridPatentSearch,
    queries: List[Dict],
    benchmark_queries_path: str,
) -> Dict:
    """Audit dataset & query provenance and check for validation/test family overlap."""
    corpus_prov = search_engine.get_corpus_provenance_summary()
    provenance_file = os.path.join(os.path.dirname(benchmark_queries_path), "benchmark_provenance.json")
    manifest = {}
    if os.path.exists(provenance_file):
        try:
            with open(provenance_file, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception:
            manifest = {}

    val_q = [q for q in queries if q.get("split") == "val"]
    test_q = [q for q in queries if q.get("split") == "test"]
    val_fams = {q.get("family_id") for q in val_q if q.get("family_id")}
    test_fams = {q.get("family_id") for q in test_q if q.get("family_id")}
    val_rels = {rid for q in val_q for rid in q.get("relevant_ids", [])}
    test_rels = {rid for q in test_q for rid in q.get("relevant_ids", [])}

    is_synthetic = (
        corpus_prov["synthetic_records"] > 0
        or any(bool(q.get("is_synthetic")) for q in queries)
        or bool(manifest.get("is_synthetic", False))
    )
    rel_origins = sorted({str(q.get("relevance_label_origin", "unspecified")) for q in queries})

    return {
        "is_synthetic_benchmark": is_synthetic,
        "evidence_classification": (
            "SYNTHETIC_DEMONSTRATION_ONLY"
            if is_synthetic else "VERIFIED_EXTERNAL_BENCHMARK"
        ),
        "relevance_label_origins": rel_origins,
        "val_count": len(val_q),
        "test_count": len(test_q),
        "val_test_family_overlap": len(val_fams.intersection(test_fams)),
        "val_test_doc_overlap": len(val_rels.intersection(test_rels)),
        "corpus_provenance": corpus_prov,
    }


def _split_val_and_test(all_queries: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    """Split queries strictly into development/validation and unseen test sets."""
    val_queries = [q for q in all_queries if q.get("split") in ("val", "dev")]
    test_queries = [q for q in all_queries if q.get("split") == "test"]
    if not val_queries or not test_queries:
        raise ValueError(
            "Benchmark queries must explicitly define non-empty 'val' (or 'dev') and 'test' splits "
            "to prevent tuning alpha on evaluation queries."
        )
    return val_queries, test_queries


def _evaluate_query_set(
    search_engine: HybridPatentSearch,
    queries: List[Dict],
    mode: str,
    lexical_weight: float = 0.5,
    retrieval_scope: str = "whole_document",
    section_weights: Optional[Dict[str, float]] = None,
    rrf_k: int = 60,
    rrf_lexical_weight: float = 0.5,
    top_candidates_for_rerank: int = 20,
    query_transform: Optional[Callable[[str], str]] = None,
    eval_top_k: int = 50,
    deduplicate_families: bool = False,
    rerank_strategy: str = "adaptive_margin",
    rerank_batch_size: int = 32,
    rerank_max_length: Optional[int] = 256,
    use_rerank_cache: bool = True,
) -> Tuple[Dict, List[Dict], List[float]]:
    """Run a single retrieval configuration over a list of queries and collect full IR + timing metrics."""
    if not queries:
        raise ValueError("Cannot evaluate an empty query list.")

    aps: List[float] = []
    rrs: List[float] = []
    fam_aps: List[float] = []
    fam_rrs: List[float] = []
    fam_r10: List[float] = []
    uniq_fams_10: List[float] = []
    p_at_k = {1: [], 5: [], 10: []}
    r_at_k = {5: [], 10: [], 50: []}
    ndcg_at_k = {5: [], 10: []}
    latencies_ms: List[float] = []
    per_query_rows: List[Dict] = []

    pid_to_fam = dict(
        zip(
            search_engine.patents["patent_id"].astype(str),
            search_engine.patents["family_id"].astype(str),
        )
    )

    for q in queries:
        q_raw = q["query"]
        q_exec = query_transform(q_raw) if query_transform else q_raw
        rel_set = set(q["relevant_ids"])
        rel_fams = {pid_to_fam.get(rid, rid) for rid in rel_set}
        if not rel_fams and q.get("family_id"):
            rel_fams = {str(q["family_id"])}

        t0 = time.perf_counter()
        res_df, _ = search_engine.search(
            q_exec,
            top_k=eval_top_k,
            lexical_weight=lexical_weight,
            mode=mode,
            top_candidates_for_rerank=top_candidates_for_rerank,
            rerank_strategy=rerank_strategy,
            rerank_batch_size=rerank_batch_size,
            rerank_max_length=rerank_max_length,
            use_rerank_cache=use_rerank_cache,
            retrieval_scope=retrieval_scope,
            section_weights=section_weights,
            rrf_k=rrf_k,
            rrf_lexical_weight=rrf_lexical_weight,
            deduplicate_families=deduplicate_families,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        retrieved_ids = res_df["patent_id"].tolist() if not res_df.empty else []
        ap = compute_average_precision(retrieved_ids, rel_set)
        rr = compute_reciprocal_rank(retrieved_ids, rel_set)
        aps.append(ap)
        rrs.append(rr)

        # Family-level ranked list (preserving order of first appearance per patent family)
        retrieved_fams_ordered: List[str] = []
        seen_fam_set = set()
        for rid in retrieved_ids:
            fid = pid_to_fam.get(str(rid), str(rid))
            if fid not in seen_fam_set:
                seen_fam_set.add(fid)
                retrieved_fams_ordered.append(fid)

        fam_ap = compute_average_precision(retrieved_fams_ordered, rel_fams)
        fam_rr = compute_reciprocal_rank(retrieved_fams_ordered, rel_fams)
        fam_aps.append(fam_ap)
        fam_rrs.append(fam_rr)
        fam_r10.append(len(set(retrieved_fams_ordered[:10]).intersection(rel_fams)) / max(1, len(rel_fams)))
        top10_raw_fams = [pid_to_fam.get(str(rid), str(rid)) for rid in retrieved_ids[:10]]
        uniq_fams_10.append(float(len(set(top10_raw_fams))))

        for k in (1, 5, 10):
            hits = len(set(retrieved_ids[:k]).intersection(rel_set))
            p_at_k[k].append(hits / max(1, k))

        for k in (5, 10, 50):
            hits = len(set(retrieved_ids[:k]).intersection(rel_set))
            r_at_k[k].append(hits / max(1, len(rel_set)))

        graded_map = q.get("graded_relevance")
        for k in (5, 10):
            if isinstance(graded_map, dict) and graded_map:
                ndcg_at_k[k].append(compute_graded_ndcg_at_k(retrieved_ids, graded_map, k=k))
            else:
                ndcg_at_k[k].append(compute_ndcg_at_k(retrieved_ids, rel_set, k=k))

        per_query_rows.append({
            "Query_ID": q["query_id"],
            "Split": q.get("split", "unknown"),
            "Domain": q.get("domain", "General"),
            "CPC_Class": q.get("cpc_class", ""),
            "AP": round(ap, 4),
            "Family_AP": round(fam_ap, 4),
            "RR": round(rr, 4),
            "P@5": round(p_at_k[5][-1], 4),
            "P@10": round(p_at_k[10][-1], 4),
            "Recall@10": round(r_at_k[10][-1], 4),
            "Family_Recall@10": round(fam_r10[-1], 4),
            "Recall@50": round(r_at_k[50][-1], 4),
            "nDCG@10": round(ndcg_at_k[10][-1], 4),
            "Latency_ms": round(elapsed_ms, 2),
        })

    summary = {
        "MAP": float(np.mean(aps)),
        "MRR": float(np.mean(rrs)),
        "Family MAP": float(np.mean(fam_aps)),
        "Family MRR": float(np.mean(fam_rrs)),
        "Family Recall@10": float(np.mean(fam_r10)),
        "Unique Families@10": float(np.mean(uniq_fams_10)),
        "P@1": float(np.mean(p_at_k[1])),
        "P@5": float(np.mean(p_at_k[5])),
        "P@10": float(np.mean(p_at_k[10])),
        "Recall@5": float(np.mean(r_at_k[5])),
        "Recall@10": float(np.mean(r_at_k[10])),
        "Recall@50": float(np.mean(r_at_k[50])),
        "nDCG@5": float(np.mean(ndcg_at_k[5])),
        "nDCG@10": float(np.mean(ndcg_at_k[10])),
        "Avg Latency (ms)": float(np.mean(latencies_ms)),
    }
    return summary, per_query_rows, aps


def tune_alpha_on_validation(
    search_engine: HybridPatentSearch,
    val_queries: List[Dict],
    retrieval_scope: str = "whole_document",
    section_weights: Optional[Dict[str, float]] = None,
    deduplicate_families: bool = False,
) -> Tuple[float, pd.DataFrame]:
    """Perform grid sweep of convex combination weight alpha strictly on validation/dev queries."""
    if not val_queries:
        raise ValueError("Validation query set is empty; cannot tune alpha.")

    alphas = np.round(np.arange(0.0, 1.05, 0.1), 2)
    sweep_data = []
    for al in alphas:
        summary, _, _ = _evaluate_query_set(
            search_engine,
            val_queries,
            mode="hybrid_weighted",
            lexical_weight=float(al),
            retrieval_scope=retrieval_scope,
            section_weights=section_weights,
            eval_top_k=50,
            deduplicate_families=deduplicate_families,
        )
        sweep_data.append({"Alpha": float(al), "Val_MAP": round(summary["MAP"], 4)})

    sweep_df = pd.DataFrame(sweep_data)
    best_alpha = float(sweep_df.loc[sweep_df["Val_MAP"].idxmax()]["Alpha"])
    return best_alpha, sweep_df


def evaluate_engine_benchmarks(
    search_engine: HybridPatentSearch,
    benchmark_queries_path: str = "data/benchmark_queries.json",
    split_to_report: str = "test",  # 'test' (default unbiased), 'val', or 'all'
    top_candidates_for_rerank: int = 20,
    section_weights: Optional[Dict[str, float]] = None,
    deduplicate_families: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tune alpha strictly on validation queries and report final metrics on unseen test queries."""
    if not os.path.exists(benchmark_queries_path):
        raise FileNotFoundError(f"Benchmark queries file not found at: {benchmark_queries_path}")

    with open(benchmark_queries_path, "r", encoding="utf-8") as f:
        all_queries = json.load(f)

    val_queries, test_queries = _split_val_and_test(all_queries)
    prov_audit = audit_benchmark_provenance(search_engine, all_queries, benchmark_queries_path)
    if prov_audit["is_synthetic_benchmark"]:
        print("[PROVENANCE NOTICE] Running on SYNTHETIC demonstration benchmark (not real-world USPTO ground truth).")
    if prov_audit["val_test_family_overlap"] > 0:
        print(f"[LEAKAGE WARNING] {prov_audit['val_test_family_overlap']} family IDs overlap between val and test splits.")

    if split_to_report == "test":
        target_queries = test_queries
    elif split_to_report == "val":
        target_queries = val_queries
    elif split_to_report == "all":
        target_queries = all_queries
    else:
        raise ValueError(f"Invalid split_to_report '{split_to_report}'. Use 'test', 'val', or 'all'.")

    best_alpha, sweep_df = tune_alpha_on_validation(
        search_engine,
        val_queries,
        deduplicate_families=deduplicate_families,
    )
    print(f"Validation Alpha Sweep completed on {len(val_queries)} dev queries: Optimal alpha = {best_alpha:.2f} (Val MAP = {sweep_df['Val_MAP'].max():.4f})")

    sec_weights = section_weights or DEFAULT_SECTION_WEIGHTS
    configs = [
        ("BM25 (Okapi Lexical Baseline)", "lexical_only", 1.0, "whole_document", None),
        ("SBERT (Dense Semantic Baseline)", "semantic_only", 0.0, "whole_document", None),
        (f"Hybrid Convex Fusion (a={best_alpha:.1f})", "hybrid_weighted", best_alpha, "whole_document", None),
        ("Hybrid RRF (k=60)", "hybrid_rrf", 0.5, "whole_document", None),
        (f"Section-Aware Hybrid (a={best_alpha:.1f})", "hybrid_weighted", best_alpha, "section_aware", None),
        ("Two-Stage Neural Cross-Encoder", "neural_rerank", best_alpha, "whole_document", None),
        ("Query Refinement + Hybrid", "hybrid_weighted", best_alpha, "whole_document", lambda q: refine_query_for_benchmark(q, search_engine)),
    ]

    all_results = []
    per_query_data = []
    bm25_ap_vector: List[float] = []

    for idx, (name, mode_key, lex_w, scope, q_fn) in enumerate(configs):
        summary, pq_rows, aps = _evaluate_query_set(
            search_engine,
            target_queries,
            mode=mode_key,
            lexical_weight=lex_w,
            retrieval_scope=scope,
            section_weights=sec_weights,
            top_candidates_for_rerank=top_candidates_for_rerank,
            query_transform=q_fn,
            eval_top_k=50,
            deduplicate_families=deduplicate_families,
        )
        for row in pq_rows:
            row["Method"] = name
            row["Evidence_Type"] = prov_audit["evidence_classification"]
            per_query_data.append(row)

        if idx == 0:
            bm25_ap_vector = aps
            p_val_str = "Baseline"
        else:
            p_val_str = compute_paired_significance(aps, bm25_ap_vector)["label"]

        summary["Method"] = name
        summary["Wilcoxon vs BM25"] = p_val_str
        summary["Evidence Type"] = prov_audit["evidence_classification"]
        all_results.append(summary)

    summary_df = pd.DataFrame(all_results).set_index("Method")
    per_query_df = pd.DataFrame(per_query_data)
    return summary_df.round(4), sweep_df.round(4), per_query_df


def evaluate_cross_domain(
    search_engine: HybridPatentSearch,
    benchmark_queries_path: str = "data/benchmark_queries.json",
    unseen_cpc_prefixes: Tuple[str, ...] = ("A", "C", "F"),
    section_weights: Optional[Dict[str, float]] = None,
    deduplicate_families: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate same-domain (seen CPC) vs cross-domain (unseen CPC) retrieval generalization.

    Tunes alpha strictly on seen-domain validation queries, then evaluates both seen-domain
    unseen-test queries and completely unseen CPC technology categories.
    """
    with open(benchmark_queries_path, "r", encoding="utf-8") as f:
        all_queries = json.load(f)

    def _is_unseen(q: Dict) -> bool:
        cpc = str(q.get("cpc_class", "")).strip().upper()
        return any(cpc.startswith(pref) for pref in unseen_cpc_prefixes)

    seen_queries = [q for q in all_queries if not _is_unseen(q)]
    unseen_queries = [q for q in all_queries if _is_unseen(q)]

    seen_val = [q for q in seen_queries if q.get("split") in ("val", "dev")]
    seen_test = [q for q in seen_queries if q.get("split") == "test"]
    if not seen_val or not seen_test or not unseen_queries:
        raise ValueError("Insufficient seen/unseen split queries for cross-domain evaluation.")

    best_alpha, _ = tune_alpha_on_validation(
        search_engine,
        seen_val,
        deduplicate_families=deduplicate_families,
    )

    pipelines = [
        ("BM25 (Lexical)", "lexical_only", 1.0, "whole_document"),
        ("SBERT (Dense)", "semantic_only", 0.0, "whole_document"),
        (f"Hybrid Convex (a={best_alpha:.1f})", "hybrid_weighted", best_alpha, "whole_document"),
        ("Hybrid RRF (k=60)", "hybrid_rrf", 0.5, "whole_document"),
        (f"Section-Aware Hybrid (a={best_alpha:.1f})", "hybrid_weighted", best_alpha, "section_aware"),
        ("Cross-Encoder Re-Rank", "neural_rerank", best_alpha, "whole_document"),
    ]

    cross_rows = []
    for partition_name, q_subset in [
        ("Same-Domain (Seen CPCs)", seen_test),
        (f"Cross-Domain (Unseen CPCs: {', '.join(unseen_cpc_prefixes)})", unseen_queries),
    ]:
        for name, mode_key, lex_w, scope in pipelines:
            summary, _, _ = _evaluate_query_set(
                search_engine,
                q_subset,
                mode=mode_key,
                lexical_weight=lex_w,
                retrieval_scope=scope,
                section_weights=section_weights or DEFAULT_SECTION_WEIGHTS,
                eval_top_k=50,
                deduplicate_families=deduplicate_families,
            )
            cross_rows.append({
                "Domain Partition": partition_name,
                "Queries": len(q_subset),
                "Method": name,
                "MAP": round(summary["MAP"], 4),
                "MRR": round(summary["MRR"], 4),
                "P@5": round(summary["P@5"], 4),
                "P@10": round(summary["P@10"], 4),
                "Recall@10": round(summary["Recall@10"], 4),
                "Recall@50": round(summary["Recall@50"], 4),
                "nDCG@10": round(summary["nDCG@10"], 4),
                "Avg Latency (ms)": round(summary["Avg Latency (ms)"], 2),
            })

    by_domain: Dict[str, List[Dict]] = {}
    for q in all_queries:
        by_domain.setdefault(q.get("domain", "General"), []).append(q)

    category_rows = []
    for dom, q_list in sorted(by_domain.items()):
        seen_tag = "Unseen Cross-Domain" if all(_is_unseen(q) for q in q_list) else "Seen Tuning-Domain"
        for name, mode_key, lex_w, scope in [
            ("BM25", "lexical_only", 1.0, "whole_document"),
            ("SBERT", "semantic_only", 0.0, "whole_document"),
            ("Hybrid Convex", "hybrid_weighted", best_alpha, "whole_document"),
            ("Section-Aware Hybrid", "hybrid_weighted", best_alpha, "section_aware"),
        ]:
            summary, _, _ = _evaluate_query_set(
                search_engine,
                q_list,
                mode=mode_key,
                lexical_weight=lex_w,
                retrieval_scope=scope,
                section_weights=section_weights or DEFAULT_SECTION_WEIGHTS,
                eval_top_k=50,
                deduplicate_families=deduplicate_families,
            )
            category_rows.append({
                "Category": dom,
                "Split Type": seen_tag,
                "Queries": len(q_list),
                "Method": name,
                "MAP": round(summary["MAP"], 4),
                "P@5": round(summary["P@5"], 4),
                "Recall@10": round(summary["Recall@10"], 4),
                "nDCG@10": round(summary["nDCG@10"], 4),
            })

    return pd.DataFrame(cross_rows), pd.DataFrame(category_rows)


def _plot_comparison_bar(
    df: pd.DataFrame,
    title: str,
    out_path: str,
    metrics: Tuple[str, ...] = ("MAP", "MRR", "P@5", "P@10", "Recall@10", "Recall@50", "nDCG@10"),
) -> Optional[str]:
    """Generate grouped bar chart if matplotlib is available; otherwise skip PNG gracefully."""
    if not HAS_MATPLOTLIB or plt is None:
        return None

    methods = list(df.index)
    x = np.arange(len(metrics))
    width = 0.72 / max(1, len(methods))

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=160)
    palette = ["#3b82f6", "#8b5cf6", "#10b981", "#f59e0b", "#ef4444"]
    for idx, method in enumerate(methods):
        vals = [float(df.loc[method, m]) for m in metrics]
        offset = (idx - (len(methods) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width * 0.92, label=method, color=palette[idx % len(palette)])
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(b.get_x() + b.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=min(3, len(methods)), frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_comprehensive_research_suite(
    csv_path: str = "data/patents_real_benchmark.csv",
    benchmark_queries_path: str = "data/benchmark_queries.json",
    results_dir: str = "results",
    base_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    patent_model_candidates: Optional[List[Tuple[str, str]]] = None,
    deduplicate_families: bool = False,
) -> Dict:
    """Run all standardized experimental comparisons + cross-domain evaluation and export tables."""
    os.makedirs(results_dir, exist_ok=True)
    with open(benchmark_queries_path, "r", encoding="utf-8") as f:
        all_queries = json.load(f)

    val_queries, test_queries = _split_val_and_test(all_queries)
    base_engine = HybridPatentSearch(csv_path=csv_path, model_name=base_model_name, enable_cross_encoder=True)
    prov_audit = audit_benchmark_provenance(base_engine, all_queries, benchmark_queries_path)

    best_alpha, sweep_df = tune_alpha_on_validation(
        base_engine,
        val_queries,
        deduplicate_families=deduplicate_families,
    )
    sweep_df.to_csv(os.path.join(results_dir, "alpha_sweep.csv"), index=False)

    eval_specs = [
        ("BM25 (Lexical)", "lexical_only", 1.0, "whole_document", None),
        ("SBERT (General MiniLM)", "semantic_only", 0.0, "whole_document", None),
        (f"Convex Combination (a={best_alpha:.1f})", "hybrid_weighted", best_alpha, "whole_document", None),
        ("RRF (k=60, w=0.5)", "hybrid_rrf", 0.5, "whole_document", None),
        (f"Section-Aware Hybrid (a={best_alpha:.1f})", "hybrid_weighted", best_alpha, "section_aware", None),
        ("Cross-Encoder (after Convex)", "neural_rerank", best_alpha, "whole_document", None),
        ("Cross-Encoder (after RRF)", "rrf_rerank", 0.5, "whole_document", None),
        ("Before Query Refinement (Hybrid)", "hybrid_weighted", best_alpha, "whole_document", None),
        (
            "After Query Refinement (Hybrid)",
            "hybrid_weighted",
            best_alpha,
            "whole_document",
            lambda q: refine_query_for_benchmark(q, base_engine),
        ),
    ]

    metrics_map: Dict[str, Dict] = {}
    aps_map: Dict[str, List[float]] = {}
    for label, mode_key, lex_w, scope, q_fn in eval_specs:
        if label == "Before Query Refinement (Hybrid)":
            base_lbl = f"Convex Combination (a={best_alpha:.1f})"
            metrics_map[label] = dict(metrics_map[base_lbl])
            aps_map[label] = list(aps_map[base_lbl])
            continue
        summary, _, aps = _evaluate_query_set(
            base_engine,
            test_queries,
            mode=mode_key,
            lexical_weight=lex_w,
            retrieval_scope=scope,
            section_weights=DEFAULT_SECTION_WEIGHTS,
            eval_top_k=50,
            query_transform=q_fn,
            deduplicate_families=deduplicate_families,
        )
        metrics_map[label] = summary
        aps_map[label] = aps

    if patent_model_candidates is None:
        patent_model_candidates = [
            ("Domain-Adapted Patent SBERT (Local Fine-Tuned)", "models/patent_hybrid_finetuned"),
            ("PatentSBERTa (AI-Growth-Lab)", "AI-Growth-Lab/PatentSBERTa"),
        ]

    sbert_models_rows = {"General SBERT (all-MiniLM-L6-v2)": dict(metrics_map["SBERT (General MiniLM)"])}
    sbert_models_aps = {"General SBERT (all-MiniLM-L6-v2)": list(aps_map["SBERT (General MiniLM)"])}

    for m_label, m_path in patent_model_candidates:
        try:
            alt_engine = HybridPatentSearch(csv_path=csv_path, model_name=m_path, enable_cross_encoder=False)
            alt_sum, _, alt_aps = _evaluate_query_set(
                alt_engine,
                test_queries,
                mode="semantic_only",
                lexical_weight=0.0,
                retrieval_scope="whole_document",
                eval_top_k=50,
                deduplicate_families=deduplicate_families,
            )
            sbert_models_rows[m_label] = alt_sum
            sbert_models_aps[m_label] = alt_aps
        except Exception as exc:
            print(f"Skipping unavailable model '{m_label}' ({m_path}): {exc}")

    comparison_pairs = [
        ("1_bm25_vs_sbert", "BM25 vs General SBERT", "BM25 (Lexical)", "SBERT (General MiniLM)"),
        ("2_rrf_vs_convex", "RRF vs Convex Combination", "RRF (k=60, w=0.5)", f"Convex Combination (a={best_alpha:.1f})"),
        ("3_whole_vs_section", "Whole-Document vs Section-Aware Retrieval", f"Convex Combination (a={best_alpha:.1f})", f"Section-Aware Hybrid (a={best_alpha:.1f})"),
        ("5_query_refinement", "Before vs After Query Refinement", "Before Query Refinement (Hybrid)", "After Query Refinement (Hybrid)"),
        ("6_cross_encoder", "Before vs After Cross-Encoder Re-Ranking", f"Convex Combination (a={best_alpha:.1f})", "Cross-Encoder (after Convex)"),
    ]

    pairwise_rows = []
    chart_paths = {}

    for slug, comp_title, lbl_a, lbl_b in comparison_pairs:
        sig = compute_paired_significance(aps_map[lbl_b], aps_map[lbl_a])
        delta_ci = compute_paired_bootstrap_ci(aps_map[lbl_b], aps_map[lbl_a], n_bootstrap=1000, seed=42)
        sub_df = pd.DataFrame({lbl_a: metrics_map[lbl_a], lbl_b: metrics_map[lbl_b]}).T.round(4)
        fig_path = os.path.join(results_dir, f"{slug}.png")
        saved = _plot_comparison_bar(sub_df, comp_title, fig_path)
        if saved:
            chart_paths[slug] = saved

        for role, lbl in [("Baseline/Before", lbl_a), ("Challenger/After", lbl_b)]:
            map_ci = compute_bootstrap_ci(aps_map[lbl], n_bootstrap=1000, seed=42)
            row = {"Comparison": comp_title, "Variant": lbl, "Role": role}
            row.update({k: round(v, 4) for k, v in metrics_map[lbl].items()})
            row["MAP_95CI"] = map_ci["formatted"]
            row["Delta_MAP_95CI"] = delta_ci["formatted_delta"] if role == "Challenger/After" else "-"
            row["Wilcoxon_p (B vs A)"] = sig["label"] if role == "Challenger/After" else "-"
            row["t_test_p (B vs A)"] = f"{sig['ttest_p']:.3e}" if (role == "Challenger/After" and sig["ttest_p"] is not None) else "-"
            row["Evidence_Type"] = prov_audit["evidence_classification"]
            pairwise_rows.append(row)

    sbert_df = pd.DataFrame(sbert_models_rows).T.round(4)
    fig4_path = os.path.join(results_dir, "4_general_vs_patent_sbert.png")
    saved4 = _plot_comparison_bar(sbert_df, "General SBERT vs Patent-Specific Embeddings", fig4_path)
    if saved4:
        chart_paths["4_general_vs_patent_sbert"] = saved4

    base_sbert_aps = sbert_models_aps["General SBERT (all-MiniLM-L6-v2)"]
    for lbl, row_metrics in sbert_models_rows.items():
        is_base = lbl == "General SBERT (all-MiniLM-L6-v2)"
        sig = compute_paired_significance(sbert_models_aps[lbl], base_sbert_aps) if not is_base else None
        map_ci = compute_bootstrap_ci(sbert_models_aps[lbl], n_bootstrap=1000, seed=42)
        delta_ci = (
            compute_paired_bootstrap_ci(sbert_models_aps[lbl], base_sbert_aps, n_bootstrap=1000, seed=42)
            if not is_base
            else None
        )
        row = {
            "Comparison": "General vs Patent-Specific SBERT",
            "Variant": lbl,
            "Role": "Baseline/Before" if is_base else "Challenger/After",
        }
        row.update({k: round(v, 4) for k, v in row_metrics.items()})
        row["MAP_95CI"] = map_ci["formatted"]
        row["Delta_MAP_95CI"] = delta_ci["formatted_delta"] if delta_ci else "-"
        row["Wilcoxon_p (B vs A)"] = sig["label"] if sig else "-"
        row["t_test_p (B vs A)"] = f"{sig['ttest_p']:.3e}" if (sig and sig["ttest_p"] is not None) else "-"
        row["Evidence_Type"] = prov_audit["evidence_classification"]
        pairwise_rows.append(row)

    pairwise_df = pd.DataFrame(pairwise_rows)
    pairwise_df.to_csv(os.path.join(results_dir, "pairwise_comparisons.csv"), index=False)

    full_summary_df = pd.DataFrame(metrics_map).T.round(4)
    full_summary_df["MAP_95CI"] = [
        compute_bootstrap_ci(aps_map[m], n_bootstrap=1000, seed=42)["formatted"]
        for m in full_summary_df.index
    ]
    full_summary_df["Evidence_Type"] = prov_audit["evidence_classification"]
    full_summary_df.to_csv(os.path.join(results_dir, "full_benchmark_summary.csv"))

    cross_df, category_df = evaluate_cross_domain(
        base_engine,
        benchmark_queries_path,
        deduplicate_families=deduplicate_families,
    )
    cross_df.to_csv(os.path.join(results_dir, "cross_domain_comparison.csv"), index=False)
    category_df.to_csv(os.path.join(results_dir, "per_category_metrics.csv"), index=False)

    if HAS_MATPLOTLIB and plt is not None:
        pivot_cd = cross_df.pivot(index="Method", columns="Domain Partition", values="MAP")
        fig_cd_path = os.path.join(results_dir, "7_cross_domain_generalization.png")
        ax = pivot_cd.plot(kind="bar", figsize=(10, 4.6), color=["#ef4444", "#3b82f6"])
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("MAP")
        ax.set_title("Same-Domain (Seen CPCs) vs Cross-Domain (Unseen CPCs) Generalization", fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(fig_cd_path, dpi=160)
        plt.close()
        chart_paths["7_cross_domain_generalization"] = fig_cd_path

    with open(os.path.join(results_dir, "evaluation_provenance.json"), "w", encoding="utf-8") as f:
        json.dump(prov_audit, f, indent=2)

    return {
        "best_alpha": best_alpha,
        "sweep_df": sweep_df,
        "full_summary_df": full_summary_df,
        "pairwise_df": pairwise_df,
        "sbert_comparison_df": sbert_df,
        "cross_domain_df": cross_df,
        "per_category_df": category_df,
        "chart_paths": chart_paths,
        "provenance_audit": prov_audit,
    }


def evaluate_real_benchmark(
    csv_path: str = "data/patents_authentic_ccdv.csv",
    queries_path: str = "data/real_benchmark_queries.json",
    qrels_path: str = "data/human_qrels_real_benchmark.json",
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    results_dir: str = "results",
    min_relevant_grade: int = 2,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict:
    """Evaluate retrieval pipelines on authentic patent records with graded human-reviewed qrels."""
    qrels_audit = verify_human_qrels_integrity(qrels_path=qrels_path, corpus_csv=csv_path)
    if qrels_audit["corpus_is_synthetic"]:
        raise ValueError("Refusing to run evaluate_real_benchmark() on a synthetic corpus CSV.")
    if qrels_audit["invalid_synthetic_count"] > 0:
        raise ValueError("Refusing synthetic/programmatic relevance labels in human qrels store.")

    enriched_queries = merge_real_queries_with_qrels(
        queries_path=queries_path,
        qrels_path=qrels_path,
        min_relevant_grade=min_relevant_grade,
    )
    val_q, test_q = _split_val_and_test(enriched_queries)
    kappa_info = compute_inter_annotator_kappa(qrels_path=qrels_path)

    engine = HybridPatentSearch(csv_path=csv_path, model_name=model_name, enable_cross_encoder=True)
    best_alpha, sweep_df = tune_alpha_on_validation(engine, val_q, deduplicate_families=False)

    specs = [
        ("BM25 (Lexical)", "lexical_only", 1.0, None),
        ("SBERT (Dense)", "semantic_only", 0.0, None),
        (f"Hybrid Convex (a={best_alpha:.1f})", "hybrid_weighted", best_alpha, None),
        ("Hybrid RRF (k=60)", "hybrid_rrf", 0.5, None),
        ("Cross-Encoder (Optimized)", "neural_rerank", best_alpha, None),
        ("Query Refinement + Hybrid", "hybrid_weighted", best_alpha, lambda q: refine_query_for_benchmark(q, engine)),
    ]

    rows = []
    bm25_aps: List[float] = []
    for idx, (label, mode_key, lex_w, q_fn) in enumerate(specs):
        summary, _, aps = _evaluate_query_set(
            engine,
            test_q,
            mode=mode_key,
            lexical_weight=lex_w,
            eval_top_k=50,
            query_transform=q_fn,
            deduplicate_families=False,
        )
        map_ci = compute_bootstrap_ci(aps, n_bootstrap=n_bootstrap, seed=seed)
        if idx == 0:
            bm25_aps = aps
            sig_lbl = "Baseline"
            delta_ci_lbl = "-"
        else:
            sig_lbl = compute_paired_significance(aps, bm25_aps)["label"]
            delta_ci_lbl = compute_paired_bootstrap_ci(aps, bm25_aps, n_bootstrap=n_bootstrap, seed=seed)["formatted_delta"]

        row = {"Method": label}
        row.update({k: round(v, 4) for k, v in summary.items()})
        row["MAP_95CI"] = map_ci["formatted"]
        row["Delta_MAP_vs_BM25_95CI"] = delta_ci_lbl
        row["Wilcoxon_vs_BM25"] = sig_lbl
        row["Benchmark_Status"] = qrels_audit["benchmark_grade_status"]
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    os.makedirs(results_dir, exist_ok=True)
    summary_df.to_csv(os.path.join(results_dir, "real_benchmark_summary.csv"), index=False)
    with open(os.path.join(results_dir, "real_benchmark_audit.json"), "w", encoding="utf-8") as f:
        json.dump({"qrels_audit": qrels_audit, "inter_annotator_kappa": kappa_info, "best_alpha": best_alpha}, f, indent=2)

    return {
        "best_alpha": best_alpha,
        "sweep_df": sweep_df,
        "summary_df": summary_df,
        "qrels_audit": qrels_audit,
        "kappa": kappa_info,
    }


def compare_embedding_models_identically(
    csv_path: str = "data/patents_real_benchmark.csv",
    benchmark_queries_path: str = "data/benchmark_queries.json",
    model_specs: Optional[List[Tuple[str, str]]] = None,
    results_dir: str = "results",
    deduplicate_families: bool = False,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Compare General SBERT, local fine-tuned model, and PatentSBERTa under identical test conditions."""
    if model_specs is None:
        model_specs = [
            ("General SBERT (all-MiniLM-L6-v2)", "sentence-transformers/all-MiniLM-L6-v2"),
            ("Fine-Tuned Patent SBERT (Local)", "models/patent_hybrid_finetuned"),
            ("PatentSBERTa (AI-Growth-Lab)", "AI-Growth-Lab/PatentSBERTa"),
        ]

    with open(benchmark_queries_path, "r", encoding="utf-8") as f:
        all_queries = json.load(f)
    val_q, test_q = _split_val_and_test(all_queries)

    rows: List[Dict] = []
    baseline_sem_aps: Optional[List[float]] = None
    baseline_hyb_aps: Optional[List[float]] = None
    baseline_rrf_aps: Optional[List[float]] = None

    for idx, (m_label, m_path) in enumerate(model_specs):
        try:
            eng = HybridPatentSearch(csv_path=csv_path, model_name=m_path, enable_cross_encoder=False)
            best_alpha, _ = tune_alpha_on_validation(eng, val_q, deduplicate_families=deduplicate_families)
            emb_dim = int(eng.embeddings.shape[1]) if eng.embeddings is not None else 0
            max_seq = int(getattr(eng.model, "max_seq_length", 0) or 0)
            prov_info = eng.get_corpus_provenance_summary()
            corpus_tag = "SYNTHETIC_DEMONSTRATION_ONLY" if prov_info["synthetic_records"] > 0 else "AUTHENTIC_CORPUS"
            model_ver = "local_finetuned" if os.path.exists(m_path) else "huggingface_cached_snapshot"
            if m_path == "AI-Growth-Lab/PatentSBERTa" and os.path.exists("results/patentsberta_model_info.json"):
                try:
                    with open("results/patentsberta_model_info.json", "r", encoding="utf-8") as pbf:
                        model_ver = json.load(pbf).get("sha", model_ver)[:12] or model_ver
                except Exception:
                    pass

            for eval_mode, mode_key, lex_w in [
                ("Dense Semantic Only", "semantic_only", 0.0),
                (f"Hybrid Convex (val-tuned a={best_alpha:.1f})", "hybrid_weighted", best_alpha),
                ("Hybrid RRF (k=60)", "hybrid_rrf", 0.5),
            ]:
                summ, _, aps = _evaluate_query_set(
                    eng,
                    test_q,
                    mode=mode_key,
                    lexical_weight=lex_w,
                    eval_top_k=50,
                    deduplicate_families=deduplicate_families,
                )
                ci = compute_bootstrap_ci(aps, n_bootstrap=n_bootstrap, seed=seed)

                if idx == 0 and eval_mode == "Dense Semantic Only":
                    baseline_sem_aps = aps
                elif idx == 0 and eval_mode.startswith("Hybrid Convex"):
                    baseline_hyb_aps = aps
                elif idx == 0 and eval_mode.startswith("Hybrid RRF"):
                    baseline_rrf_aps = aps

                if eval_mode == "Dense Semantic Only":
                    ref_aps = baseline_sem_aps
                elif eval_mode.startswith("Hybrid RRF"):
                    ref_aps = baseline_rrf_aps
                else:
                    ref_aps = baseline_hyb_aps
                if idx == 0 or ref_aps is None:
                    sig_lbl = "Baseline"
                    delta_ci = "-"
                else:
                    sig_lbl = compute_paired_significance(aps, ref_aps)["label"]
                    delta_ci = compute_paired_bootstrap_ci(aps, ref_aps, n_bootstrap=n_bootstrap, seed=seed)["formatted_delta"]

                rows.append({
                    "Model": m_label,
                    "Model_Path": m_path,
                    "Model_Version": model_ver,
                    "Max_Seq_Length": max_seq,
                    "Status": "evaluated",
                    "Corpus_Type": corpus_tag,
                    "Embedding_Dim": emb_dim,
                    "Evaluation_Mode": eval_mode,
                    "MAP": round(summ["MAP"], 4),
                    "MAP_95CI": ci["formatted"],
                    "MRR": round(summ["MRR"], 4),
                    "P@10": round(summ["P@10"], 4),
                    "Recall@10": round(summ["Recall@10"], 4),
                    "nDCG@10": round(summ["nDCG@10"], 4),
                    "Avg_Latency_ms": round(summ["Avg Latency (ms)"], 2),
                    "Delta_MAP_vs_General_95CI": delta_ci,
                    "Wilcoxon_vs_General": sig_lbl,
                })
        except Exception as exc:
            rows.append({
                "Model": m_label,
                "Model_Path": m_path,
                "Model_Version": "unavailable",
                "Max_Seq_Length": 0,
                "Status": f"unavailable ({type(exc).__name__}: {str(exc)[:110]})",
                "Corpus_Type": "N/A",
                "Embedding_Dim": 0,
                "Evaluation_Mode": "N/A",
                "MAP": None,
                "MAP_95CI": "-",
                "MRR": None,
                "P@10": None,
                "Recall@10": None,
                "nDCG@10": None,
                "Avg_Latency_ms": None,
                "Delta_MAP_vs_General_95CI": "-",
                "Wilcoxon_vs_General": "-",
            })

    out_df = pd.DataFrame(rows)
    os.makedirs(results_dir, exist_ok=True)
    out_df.to_csv(os.path.join(results_dir, "model_comparison.csv"), index=False)
    return out_df


def benchmark_cross_encoder_optimization(
    csv_path: str = "data/patents_real_benchmark.csv",
    benchmark_queries_path: str = "data/benchmark_queries.json",
    results_dir: str = "results",
    max_queries: Optional[int] = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Measure Cross-Encoder latency & ranking quality across baseline, batched, and adaptive strategies."""
    with open(benchmark_queries_path, "r", encoding="utf-8") as f:
        all_queries = json.load(f)
    val_q, test_q = _split_val_and_test(all_queries)
    eval_queries = test_q[:max_queries] if max_queries else test_q

    engine = HybridPatentSearch(csv_path=csv_path, enable_cross_encoder=True)
    best_alpha, _ = tune_alpha_on_validation(engine, val_q, deduplicate_families=False)

    configs = [
        ("Stage-1 Hybrid Only (No Re-Rank)", "hybrid_weighted", 20, "fixed_top_k", 32, 512, False),
        ("Baseline Fixed-20 (512 tok, Cold)", "neural_rerank", 20, "fixed_top_k", 1, 512, False),
        ("Batched Fixed-20 (batch=32, 256 tok, Cold)", "neural_rerank", 20, "fixed_top_k", 32, 256, False),
        ("Adaptive Margin (M<=12, batch=32, 256 tok, Cold)", "neural_rerank", 12, "adaptive_margin", 32, 256, False),
        ("Adaptive Margin + Cache (Warm Repeat)", "neural_rerank", 12, "adaptive_margin", 32, 256, True),
    ]

    rows: List[Dict] = []
    baseline_latency: Optional[float] = None

    for label, mode_key, top_cand, strat, bsz, max_len, use_cache in configs:
        engine._ce_pair_cache.clear()
        if use_cache:
            # Prime cache once before timing warm repeat
            _evaluate_query_set(
                engine,
                eval_queries,
                mode=mode_key,
                lexical_weight=best_alpha,
                top_candidates_for_rerank=top_cand,
                eval_top_k=50,
                rerank_strategy=strat,
                rerank_batch_size=bsz,
                rerank_max_length=max_len,
                use_rerank_cache=True,
            )

        summ, _, aps = _evaluate_query_set(
            engine,
            eval_queries,
            mode=mode_key,
            lexical_weight=best_alpha,
            top_candidates_for_rerank=top_cand,
            eval_top_k=50,
            rerank_strategy=strat,
            rerank_batch_size=bsz,
            rerank_max_length=max_len,
            use_rerank_cache=use_cache,
        )
        lat = float(summ["Avg Latency (ms)"])
        if label.startswith("Baseline Fixed-20"):
            baseline_latency = lat
        speedup = round(baseline_latency / max(0.01, lat), 2) if baseline_latency else 1.0
        ci = compute_bootstrap_ci(aps, n_bootstrap=n_bootstrap, seed=seed)

        rows.append({
            "Configuration": label,
            "Queries": len(eval_queries),
            "Strategy": strat,
            "Max_Candidates": top_cand if mode_key == "neural_rerank" else 0,
            "Batch_Size": bsz,
            "Max_Tokens": max_len,
            "Cache_Enabled": use_cache,
            "MAP": round(summ["MAP"], 4),
            "MAP_95CI": ci["formatted"],
            "MRR": round(summ["MRR"], 4),
            "nDCG@10": round(summ["nDCG@10"], 4),
            "Avg_Latency_ms": round(lat, 2),
            "Speedup_vs_Baseline": f"{speedup:.2f}x",
        })

    df_out = pd.DataFrame(rows)
    os.makedirs(results_dir, exist_ok=True)
    df_out.to_csv(os.path.join(results_dir, "rerank_latency_benchmark.csv"), index=False)
    return df_out


if __name__ == "__main__":
    suite = run_comprehensive_research_suite()
    print(f"\n=== EVIDENCE CLASSIFICATION: {suite['provenance_audit']['evidence_classification']} ===")
    print(f"Val/Test Split: {suite['provenance_audit']['val_count']} val / {suite['provenance_audit']['test_count']} test (family overlap={suite['provenance_audit']['val_test_family_overlap']})")
    print("\n=== FULL BENCHMARK SUMMARY (Held-Out Test Queries) ===")
    print(suite["full_summary_df"].to_string())
    print("\n=== GENERAL VS PATENT-SPECIFIC SBERT ===")
    print(suite["sbert_comparison_df"].to_string())
    print("\n=== CROSS-DOMAIN GENERALIZATION ===")
    print(suite["cross_domain_df"].to_string(index=False))
