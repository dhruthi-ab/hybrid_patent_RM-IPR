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
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union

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
from search_engine import (
    DEFAULT_SECTION_WEIGHTS,
    HybridPatentSearch,
    parse_iso_date_str,
    patent_tokenize,
)

PRECISION_K_CONVENTION_NOTE = (
    "Precision@K follows the standard TREC fixed-cutoff convention: dividing relevant hits in top-K "
    "by fixed K even when fewer than K documents are returned (penalizing incomplete result lists). "
    "Pass convention='returned_k' to divide by min(K, len(ranked_ids)) instead."
)


def compute_precision_at_k(
    ranked_ids: List[str],
    relevant_set: set,
    k: int = 10,
    convention: str = "fixed_k",
) -> float:
    """Compute Precision@K using documented TREC fixed-cutoff ('fixed_k') or 'returned_k' denominator.

    Args:
        ranked_ids: Ordered list of retrieved patent IDs.
        relevant_set: Ground-truth relevant patent IDs.
        k: Rank cutoff K >= 1.
        convention:
            - 'fixed_k' (default, TREC standard): divides hits by K even when len(ranked_ids) < K,
              penalizing systems that return fewer than K candidates.
            - 'returned_k': divides hits by min(K, len(ranked_ids)) (or 0.0 if empty).
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if convention not in ("fixed_k", "returned_k"):
        raise ValueError(f"Invalid precision convention '{convention}'. Use 'fixed_k' or 'returned_k'.")
    top_slice = [str(d) for d in ranked_ids[:k]]
    if not top_slice:
        return 0.0
    hits = len(set(top_slice).intersection({str(r) for r in relevant_set}))
    denom = k if convention == "fixed_k" else len(top_slice)
    return float(hits / max(1, denom))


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


def compute_ndcg_at_k(
    ranked_ids: List[str],
    relevance: Union[set, Dict[str, Union[int, float]]],
    k: int = 10,
) -> float:
    """Compute Normalized Discounted Cumulative Gain (nDCG@K) supporting graded (0-3) or binary relevance.

    When `relevance` is a dict mapping patent_id -> grade, uses standard exponential gain (2^grade - 1).
    When `relevance` is a set, falls back to binary gain (0 or 1).
    """
    if isinstance(relevance, dict):
        return compute_graded_ndcg_at_k(ranked_ids, relevance, k=k)

    k_eval = min(k, len(ranked_ids))
    dcg = 0.0
    for i in range(k_eval):
        rel = 1.0 if ranked_ids[i] in relevance else 0.0
        dcg += rel / np.log2(i + 2)

    ideal_hits = min(k, len(relevance))
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return float(dcg / idcg) if idcg > 0 else 0.0


def compute_vocabulary_mismatch_cohort(
    search_engine: HybridPatentSearch,
    queries: List[Dict],
) -> Dict[str, set]:
    """Identify relevant documents with zero lexical token overlap with the query using `patent_tokenize`.

    Uses the exact same patent domain tokenizer (`patent_tokenize`) as BM25 retrieval rather than
    naive whitespace `.split()`.
    """
    doc_token_lookup: Dict[str, set] = {}
    for pid, toks in zip(search_engine.patents["patent_id"].astype(str), search_engine.tokenized_corpus):
        doc_token_lookup[pid] = set(toks)

    mismatch_by_qid: Dict[str, set] = {}
    for q in queries:
        qid = str(q.get("query_id", q.get("query", "")))
        q_toks = set(patent_tokenize(q.get("query", "")))
        mismatched = set()
        for rid in q.get("relevant_ids", []):
            rid_s = str(rid)
            doc_toks = doc_token_lookup.get(rid_s)
            if doc_toks is None:
                continue
            if not q_toks.intersection(doc_toks):
                mismatched.add(rid_s)
        mismatch_by_qid[qid] = mismatched
    return mismatch_by_qid


def _paired_sign_flip_permutation_p(diff: np.ndarray, n_permutations: int = 10000, seed: int = 42) -> float:
    """Compute exact (n_nz <= 12) or seeded Monte-Carlo two-sided paired sign-flip permutation p-value."""
    nz = diff[np.abs(diff) > 1e-12]
    m = len(nz)
    if m == 0:
        return 1.0
    obs = abs(float(np.mean(nz)))
    if m <= 12:
        # Exact enumeration over 2^m sign assignments
        signs = np.array(np.meshgrid(*([[-1.0, 1.0]] * m))).T.reshape(-1, m)
        perm_means = np.abs(signs @ nz) / m
        return float(np.mean(perm_means >= obs - 1e-12))

    rng = np.random.default_rng(int(seed))
    signs = rng.choice([-1.0, 1.0], size=(max(1000, int(n_permutations)), m))
    perm_means = np.abs(signs @ nz) / m
    return float((np.sum(perm_means >= obs - 1e-12) + 1.0) / (len(perm_means) + 1.0))


def apply_multiple_comparison_correction(
    p_values: Iterable[Optional[float]],
    method: str = "holm",
    alpha: float = 0.05,
) -> List[Dict]:
    """Adjust p-values for multiple hypothesis testing ('holm' Holm-Bonferroni FWER or 'bh' Benjamini-Hochberg FDR)."""
    norm_method = str(method or "holm").strip().lower()
    if norm_method not in ("holm", "bh", "fdr_bh"):
        raise ValueError(f"Unsupported multiple comparison correction '{method}'. Use 'holm' or 'bh'.")

    raw_list = [None if p is None or (isinstance(p, float) and np.isnan(p)) else float(p) for p in p_values]
    indexed = [(i, p) for i, p in enumerate(raw_list) if p is not None]
    m = len(indexed)
    adjusted: List[Optional[float]] = [None] * len(raw_list)

    if m > 0:
        indexed.sort(key=lambda item: item[1])
        if norm_method == "holm":
            running_max = 0.0
            for rank_idx, (orig_idx, p_val) in enumerate(indexed):
                adj = min(1.0, p_val * (m - rank_idx))
                running_max = max(running_max, adj)
                adjusted[orig_idx] = round(running_max, 6)
        else:
            # Benjamini-Hochberg step-up
            bh_vals = [0.0] * m
            running_min = 1.0
            for rank_rev in range(m - 1, -1, -1):
                _, p_val = indexed[rank_rev]
                raw_adj = p_val * m / (rank_rev + 1)
                running_min = min(running_min, raw_adj)
                bh_vals[rank_rev] = round(min(1.0, running_min), 6)
            for rank_idx, (orig_idx, _) in enumerate(indexed):
                adjusted[orig_idx] = bh_vals[rank_idx]

    out: List[Dict] = []
    for raw_p, adj_p in zip(raw_list, adjusted):
        if adj_p is None:
            sig_lbl = "N/A"
            reject = False
        elif adj_p < 0.01:
            sig_lbl = f"{adj_p:.3e} (adj p<0.01**)"
            reject = True
        elif adj_p < alpha:
            sig_lbl = f"{adj_p:.3e} (adj p<{alpha:.2f}*)"
            reject = True
        else:
            sig_lbl = f"{adj_p:.3e} (ns after {norm_method})"
            reject = False
        out.append({
            "raw_p": raw_p,
            "adjusted_p": adj_p,
            "method": norm_method,
            "reject_null": reject,
            "label": sig_lbl,
        })
    return out


def compute_paired_significance(
    vec_a: List[float],
    vec_b: List[float],
    n_permutations: int = 10000,
    seed: int = 42,
    min_power_n: int = 10,
) -> Dict:
    """Consistent non-parametric paired significance testing protocol (Wilcoxon + exact sign-flip permutation).

    Protocol rules:
    1. Primary hypothesis test is strictly non-parametric: two-sided Wilcoxon signed-rank test
       (exact method for n_nonzero <= 25) paired with a distribution-free sign-flip permutation test.
    2. NEVER falls back to a parametric paired t-test when Wilcoxon is inapplicable or underpowered.
       For small non-zero sample sizes (n_nonzero < 6), reports exact permutation p-value with explicit
       `underpowered_low_n` status rather than substituting a t-test.
    3. `ttest_p` is recorded strictly as a secondary informational diagnostic (not used for significance).
    """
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
            "primary_p": None,
            "wilcoxon_p": None,
            "permutation_p": None,
            "ttest_p": None,
            "cohens_d": 0.0,
            "n_queries": n_total,
            "n_nonzero": n_nonzero,
            "power_warning": True,
            "test_protocol": "nonparametric_paired",
            "test_status": "insufficient_samples",
            "label": "N/A (n<2)",
        }

    if n_nonzero == 0:
        return {
            "delta_map": 0.0,
            "primary_p": 1.0,
            "wilcoxon_p": 1.0,
            "permutation_p": 1.0,
            "ttest_p": 1.0,
            "cohens_d": 0.0,
            "n_queries": n_total,
            "n_nonzero": 0,
            "power_warning": False,
            "test_protocol": "nonparametric_paired",
            "test_status": "identical_vectors",
            "label": "1.000 (identical)",
        }

    diff_std = float(np.std(diff, ddof=1))
    cohens_d = float(delta_mean / diff_std) if diff_std > 1e-12 else 0.0

    perm_p = _paired_sign_flip_permutation_p(diff, n_permutations=n_permutations, seed=seed)

    w_p: Optional[float] = None
    if n_nonzero >= 5:
        try:
            w_method = "exact" if n_nonzero <= 25 else "auto"
            w_res = wilcoxon(arr_a, arr_b, zero_method="wilcox", alternative="two-sided", method=w_method)
            if not np.isnan(w_res.pvalue):
                w_p = float(w_res.pvalue)
        except Exception:
            w_p = None

    t_p: Optional[float] = None
    if diff_std > 1e-12:
        try:
            t_res = ttest_rel(arr_a, arr_b)
            if not np.isnan(t_res.pvalue):
                t_p = float(t_res.pvalue)
        except Exception:
            t_p = None

    if w_p is not None and n_nonzero >= 6:
        primary_p = w_p
        low_power = n_total < min_power_n or n_nonzero < min_power_n
        test_status = "wilcoxon_low_power" if low_power else "wilcoxon_exact_ok"
        suffix_note = " [low-n]" if low_power else ""
    else:
        primary_p = perm_p
        low_power = True
        test_status = "exact_permutation_low_power"
        suffix_note = " [exact-perm, low-n]"

    if primary_p < 0.01:
        sig = " (p<0.01**)"
    elif primary_p < 0.05:
        sig = " (p<0.05*)"
    else:
        sig = " (ns)"

    return {
        "delta_map": round(delta_mean, 4),
        "primary_p": primary_p,
        "wilcoxon_p": w_p,
        "permutation_p": perm_p,
        "ttest_p": t_p,
        "cohens_d": round(cohens_d, 4),
        "n_queries": n_total,
        "n_nonzero": n_nonzero,
        "power_warning": low_power,
        "test_protocol": "nonparametric_wilcoxon_and_permutation",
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
    precision_convention: str = "fixed_k",
    enforce_temporal_cutoff: bool = False,
    date_basis: str = "publication",
    include_undated: bool = False,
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

    mismatch_by_qid = compute_vocabulary_mismatch_cohort(search_engine, queries)
    mismatch_total = 0
    mismatch_found_10 = 0
    ndcg_modes_used = set()
    future_leakage_total = 0

    pid_to_fam = dict(
        zip(
            search_engine.patents["patent_id"].astype(str),
            search_engine.patents["family_id"].astype(str),
        )
    )
    pid_to_pub_date = dict(
        zip(
            search_engine.patents["patent_id"].astype(str),
            search_engine.patents["publication_date"].astype(str).map(parse_iso_date_str)
            if "publication_date" in search_engine.patents.columns
            else [None] * len(search_engine.patents),
        )
    )

    for q in queries:
        q_raw = q["query"]
        q_exec = query_transform(q_raw) if query_transform else q_raw
        qid = str(q.get("query_id", q_raw))
        cutoff_dt = parse_iso_date_str(q.get("cutoff_date") or q.get("filing_date") or q.get("priority_date"))
        if enforce_temporal_cutoff and cutoff_dt is None:
            raise ValueError(f"Temporal evaluation requires a valid ISO cutoff_date for query '{qid}'.")

        raw_rel_ids = [str(rid) for rid in q.get("relevant_ids", [])]
        raw_graded = q.get("graded_relevance")
        if enforce_temporal_cutoff and cutoff_dt is not None:
            # Restrict ground-truth relevant set to documents published on or before cutoff_date
            eligible_rel_ids = [
                rid for rid in raw_rel_ids
                if pid_to_pub_date.get(rid) is not None and pid_to_pub_date[rid] <= cutoff_dt
            ]
            rel_set = set(eligible_rel_ids)
            graded_map = (
                {str(k): v for k, v in raw_graded.items() if str(k) in rel_set}
                if isinstance(raw_graded, dict)
                else None
            )
        else:
            rel_set = set(raw_rel_ids)
            graded_map = raw_graded if isinstance(raw_graded, dict) and raw_graded else None

        rel_fams = {pid_to_fam.get(rid, rid) for rid in rel_set}
        if not rel_fams and q.get("family_id"):
            rel_fams = {str(q["family_id"])}

        t0 = time.perf_counter()
        res_df, _ = search_engine.search(
            q_exec,
            top_k=eval_top_k,
            lexical_weight=lexical_weight,
            mode=mode,
            cutoff_date=cutoff_dt if enforce_temporal_cutoff else None,
            date_basis=date_basis,
            include_undated=include_undated,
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

        retrieved_ids = [str(pid) for pid in res_df["patent_id"].tolist()] if not res_df.empty else []

        if cutoff_dt is not None:
            for rpid in retrieved_ids:
                rpub = pid_to_pub_date.get(rpid)
                if rpub is not None and rpub > cutoff_dt:
                    future_leakage_total += 1

        ap = compute_average_precision(retrieved_ids, rel_set)
        rr = compute_reciprocal_rank(retrieved_ids, rel_set)
        aps.append(ap)
        rrs.append(rr)

        # Vocabulary mismatch recall @ 10 (strictly using patent_tokenize)
        q_mismatch = mismatch_by_qid.get(qid, set())
        if enforce_temporal_cutoff and cutoff_dt is not None:
            q_mismatch = q_mismatch.intersection(rel_set)
        mismatch_total += len(q_mismatch)
        mismatch_found_10 += len(set(retrieved_ids[:10]).intersection(q_mismatch))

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
            p_at_k[k].append(compute_precision_at_k(retrieved_ids, rel_set, k=k, convention=precision_convention))

        for k in (5, 10, 50):
            hits = len(set(retrieved_ids[:k]).intersection(rel_set))
            r_at_k[k].append(hits / max(1, len(rel_set)))

        for k in (5, 10):
            if isinstance(graded_map, dict) and graded_map:
                ndcg_modes_used.add("graded_0_3")
                ndcg_at_k[k].append(compute_ndcg_at_k(retrieved_ids, graded_map, k=k))
            else:
                ndcg_modes_used.add("binary_fallback")
                ndcg_at_k[k].append(compute_ndcg_at_k(retrieved_ids, rel_set, k=k))

        per_query_rows.append({
            "Query_ID": q["query_id"],
            "Split": q.get("split", "unknown"),
            "Domain": q.get("domain", "General"),
            "CPC_Class": q.get("cpc_class", ""),
            "Cutoff_Date": cutoff_dt or "",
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

    vmrr_10 = round(100.0 * mismatch_found_10 / mismatch_total, 2) if mismatch_total > 0 else np.nan
    ndcg_mode_label = (
        "graded_0_3" if ndcg_modes_used == {"graded_0_3"}
        else ("binary_fallback" if ndcg_modes_used == {"binary_fallback"} else "mixed")
    )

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
        "VMRR@10 (%)": vmrr_10,
        "Avg Latency (ms)": float(np.mean(latencies_ms)),
        "Precision@K_Convention": precision_convention,
        "nDCG_Mode": ndcg_mode_label,
        "Vocab_Mismatch_Tokenizer": "patent_tokenize",
        "Future_Leakage_Count": int(future_leakage_total),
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
    precision_convention: str = "fixed_k",
    correction_method: str = "holm",
    n_bootstrap: int = 1000,
    seed: int = 42,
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
    sig_entries: List[Optional[Dict]] = []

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
            precision_convention=precision_convention,
        )
        for row in pq_rows:
            row["Method"] = name
            row["Evidence_Type"] = prov_audit["evidence_classification"]
            per_query_data.append(row)

        map_ci = compute_bootstrap_ci(aps, n_bootstrap=n_bootstrap, seed=seed)
        summary["MAP_95CI"] = map_ci["formatted"]

        if idx == 0:
            bm25_ap_vector = aps
            sig_entries.append(None)
            summary["Delta_MAP_95CI"] = "-"
            summary["Raw_p"] = None
            summary["Test_Protocol"] = "Baseline"
        else:
            sig = compute_paired_significance(aps, bm25_ap_vector, seed=seed)
            d_ci = compute_paired_bootstrap_ci(aps, bm25_ap_vector, n_bootstrap=n_bootstrap, seed=seed)
            sig_entries.append(sig)
            summary["Delta_MAP_95CI"] = d_ci["formatted_delta"]
            summary["Raw_p"] = sig["primary_p"]
            summary["Test_Protocol"] = sig["test_status"]

        summary["Method"] = name
        summary["Evidence Type"] = prov_audit["evidence_classification"]
        all_results.append(summary)

    # Apply multiple-comparison correction across all challenger vs BM25 hypotheses
    challenger_p = [e["primary_p"] if e is not None else None for e in sig_entries[1:]]
    holm_adj = apply_multiple_comparison_correction(challenger_p, method=correction_method)
    bh_adj = apply_multiple_comparison_correction(challenger_p, method="bh")

    all_results[0]["Wilcoxon vs BM25"] = "Baseline"
    all_results[0]["Holm_Adj_p"] = "-"
    all_results[0]["BH_Adj_p"] = "-"
    for c_idx, res_row in enumerate(all_results[1:]):
        sig_d = sig_entries[c_idx + 1]
        h_d = holm_adj[c_idx]
        b_d = bh_adj[c_idx]
        res_row["Wilcoxon vs BM25"] = f"{sig_d['label']} -> {h_d['label']}"
        res_row["Holm_Adj_p"] = h_d["adjusted_p"]
        res_row["BH_Adj_p"] = b_d["adjusted_p"]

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

    pair_sigs: List[Dict] = []
    pair_deltas: List[Dict] = []
    for slug, comp_title, lbl_a, lbl_b in comparison_pairs:
        sig = compute_paired_significance(aps_map[lbl_b], aps_map[lbl_a])
        delta_ci = compute_paired_bootstrap_ci(aps_map[lbl_b], aps_map[lbl_a], n_bootstrap=1000, seed=42)
        pair_sigs.append(sig)
        pair_deltas.append(delta_ci)
        sub_df = pd.DataFrame({lbl_a: metrics_map[lbl_a], lbl_b: metrics_map[lbl_b]}).T.round(4)
        fig_path = os.path.join(results_dir, f"{slug}.png")
        saved = _plot_comparison_bar(sub_df, comp_title, fig_path)
        if saved:
            chart_paths[slug] = saved

    pair_holm = apply_multiple_comparison_correction([s["primary_p"] for s in pair_sigs], method="holm")
    pair_bh = apply_multiple_comparison_correction([s["primary_p"] for s in pair_sigs], method="bh")

    for idx_p, (slug, comp_title, lbl_a, lbl_b) in enumerate(comparison_pairs):
        sig = pair_sigs[idx_p]
        delta_ci = pair_deltas[idx_p]
        holm_c = pair_holm[idx_p]
        bh_c = pair_bh[idx_p]
        for role, lbl in [("Baseline/Before", lbl_a), ("Challenger/After", lbl_b)]:
            map_ci = compute_bootstrap_ci(aps_map[lbl], n_bootstrap=1000, seed=42)
            row = {"Comparison": comp_title, "Variant": lbl, "Role": role}
            row.update({k: round(v, 4) if isinstance(v, (int, float)) else v for k, v in metrics_map[lbl].items()})
            row["MAP_95CI"] = map_ci["formatted"]
            row["Delta_MAP_95CI"] = delta_ci["formatted_delta"] if role == "Challenger/After" else "-"
            row["Raw_p (B vs A)"] = sig["label"] if role == "Challenger/After" else "-"
            row["Holm_Adj_p (B vs A)"] = holm_c["label"] if role == "Challenger/After" else "-"
            row["BH_Adj_p (B vs A)"] = bh_c["label"] if role == "Challenger/After" else "-"
            row["Wilcoxon_p (B vs A)"] = holm_c["label"] if role == "Challenger/After" else "-"
            row["Test_Protocol"] = sig["test_status"] if role == "Challenger/After" else "-"
            row["Evidence_Type"] = prov_audit["evidence_classification"]
            pairwise_rows.append(row)

    sbert_df = pd.DataFrame(sbert_models_rows).T.round(4)
    fig4_path = os.path.join(results_dir, "4_general_vs_patent_sbert.png")
    saved4 = _plot_comparison_bar(sbert_df, "General SBERT vs Patent-Specific Embeddings", fig4_path)
    if saved4:
        chart_paths["4_general_vs_patent_sbert"] = saved4

    base_sbert_aps = sbert_models_aps["General SBERT (all-MiniLM-L6-v2)"]
    sbert_challengers = [lbl for lbl in sbert_models_rows if lbl != "General SBERT (all-MiniLM-L6-v2)"]
    sbert_sigs = {
        lbl: compute_paired_significance(sbert_models_aps[lbl], base_sbert_aps)
        for lbl in sbert_challengers
    }
    sbert_holm = apply_multiple_comparison_correction([sbert_sigs[lbl]["primary_p"] for lbl in sbert_challengers], method="holm")
    sbert_bh = apply_multiple_comparison_correction([sbert_sigs[lbl]["primary_p"] for lbl in sbert_challengers], method="bh")
    sbert_holm_map = dict(zip(sbert_challengers, sbert_holm))
    sbert_bh_map = dict(zip(sbert_challengers, sbert_bh))

    for lbl, row_metrics in sbert_models_rows.items():
        is_base = lbl == "General SBERT (all-MiniLM-L6-v2)"
        sig = sbert_sigs.get(lbl)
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
        row.update({k: round(v, 4) if isinstance(v, (int, float)) else v for k, v in row_metrics.items()})
        row["MAP_95CI"] = map_ci["formatted"]
        row["Delta_MAP_95CI"] = delta_ci["formatted_delta"] if delta_ci else "-"
        row["Raw_p (B vs A)"] = sig["label"] if sig else "-"
        row["Holm_Adj_p (B vs A)"] = sbert_holm_map[lbl]["label"] if lbl in sbert_holm_map else "-"
        row["BH_Adj_p (B vs A)"] = sbert_bh_map[lbl]["label"] if lbl in sbert_bh_map else "-"
        row["Wilcoxon_p (B vs A)"] = sbert_holm_map[lbl]["label"] if lbl in sbert_holm_map else "-"
        row["Test_Protocol"] = sig["test_status"] if sig else "-"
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
    sig_list: List[Optional[Dict]] = []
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
            sig_list.append(None)
            delta_ci_lbl = "-"
            raw_p_lbl = "Baseline"
            proto_lbl = "Baseline"
        else:
            sig = compute_paired_significance(aps, bm25_aps, seed=seed)
            sig_list.append(sig)
            delta_ci_lbl = compute_paired_bootstrap_ci(aps, bm25_aps, n_bootstrap=n_bootstrap, seed=seed)["formatted_delta"]
            raw_p_lbl = sig["label"]
            proto_lbl = sig["test_status"]

        row = {"Method": label}
        row.update({k: round(v, 4) if isinstance(v, (int, float)) else v for k, v in summary.items()})
        row["MAP_95CI"] = map_ci["formatted"]
        row["Delta_MAP_vs_BM25_95CI"] = delta_ci_lbl
        row["Raw_p_vs_BM25"] = raw_p_lbl
        row["Test_Protocol"] = proto_lbl
        row["Benchmark_Status"] = qrels_audit["benchmark_grade_status"]
        rows.append(row)

    chall_p = [s["primary_p"] if s is not None else None for s in sig_list[1:]]
    holm_c = apply_multiple_comparison_correction(chall_p, method="holm")
    bh_c = apply_multiple_comparison_correction(chall_p, method="bh")
    rows[0]["Holm_Adj_p_vs_BM25"] = "Baseline"
    rows[0]["BH_Adj_p_vs_BM25"] = "Baseline"
    rows[0]["Wilcoxon_vs_BM25"] = "Baseline"
    for c_i, r_row in enumerate(rows[1:]):
        r_row["Holm_Adj_p_vs_BM25"] = holm_c[c_i]["label"]
        r_row["BH_Adj_p_vs_BM25"] = bh_c[c_i]["label"]
        r_row["Wilcoxon_vs_BM25"] = f"{r_row['Raw_p_vs_BM25']} -> {holm_c[c_i]['label']}"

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
    raw_p_indices: List[Tuple[int, Optional[float]]] = []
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
                    primary_p = None
                    proto = "Baseline"
                else:
                    sig = compute_paired_significance(aps, ref_aps, seed=seed)
                    sig_lbl = sig["label"]
                    primary_p = sig["primary_p"]
                    proto = sig["test_status"]
                    delta_ci = compute_paired_bootstrap_ci(aps, ref_aps, n_bootstrap=n_bootstrap, seed=seed)["formatted_delta"]

                row_idx = len(rows)
                if primary_p is not None:
                    raw_p_indices.append((row_idx, primary_p))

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
                    "VMRR@10 (%)": summ["VMRR@10 (%)"],
                    "Avg_Latency_ms": round(summ["Avg Latency (ms)"], 2),
                    "Delta_MAP_vs_General_95CI": delta_ci,
                    "Wilcoxon_vs_General": sig_lbl,
                    "Holm_Adj_p": "-" if idx == 0 else "N/A",
                    "BH_Adj_p": "-" if idx == 0 else "N/A",
                    "Test_Protocol": proto,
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
                "VMRR@10 (%)": None,
                "Avg_Latency_ms": None,
                "Delta_MAP_vs_General_95CI": "-",
                "Wilcoxon_vs_General": "-",
                "Holm_Adj_p": "-",
                "BH_Adj_p": "-",
                "Test_Protocol": "-",
            })

    if raw_p_indices:
        p_vals = [p for _, p in raw_p_indices]
        holm_res = apply_multiple_comparison_correction(p_vals, method="holm")
        bh_res = apply_multiple_comparison_correction(p_vals, method="bh")
        for idx_c, (r_i, _) in enumerate(raw_p_indices):
            rows[r_i]["Holm_Adj_p"] = holm_res[idx_c]["label"]
            rows[r_i]["BH_Adj_p"] = bh_res[idx_c]["label"]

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


def evaluate_temporal_prior_art(
    search_engine: Optional[HybridPatentSearch] = None,
    csv_path: str = "data/patents_real_benchmark.csv",
    benchmark_queries_path: str = "data/benchmark_queries.json",
    queries: Optional[List[Dict]] = None,
    split_to_report: str = "test",
    date_basis: str = "publication",
    include_undated: bool = False,
    results_dir: str = "results",
    deduplicate_families: bool = False,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict:
    """Evaluate historically valid prior-art retrieval enforcing per-query publication cutoff dates.

    For each query with a defined `cutoff_date`, restricts candidate documents to those published
    on or before `cutoff_date` (`publication_date <= cutoff_date`) and audits that zero future
    publications appear in retrieved rankings. Also compares against an unfiltered run to quantify
    potential future-publication leakage.
    """
    eng = search_engine or HybridPatentSearch(csv_path=csv_path, enable_cross_encoder=False)
    if queries is None:
        if not os.path.exists(benchmark_queries_path):
            raise FileNotFoundError(f"Queries file not found: {benchmark_queries_path}")
        with open(benchmark_queries_path, "r", encoding="utf-8") as f:
            all_queries = json.load(f)
    else:
        all_queries = list(queries)

    if split_to_report in ("val", "dev"):
        target_queries = [q for q in all_queries if q.get("split") in ("val", "dev")]
    elif split_to_report == "test":
        target_queries = [q for q in all_queries if q.get("split") == "test"]
    elif split_to_report == "all":
        target_queries = list(all_queries)
    else:
        raise ValueError(f"Invalid split_to_report '{split_to_report}'. Use 'test', 'val', or 'all'.")

    if not target_queries:
        target_queries = list(all_queries)

    # Filter queries that have valid cutoff dates and >= 1 pre-cutoff relevant document
    pid_to_pub = dict(
        zip(
            eng.patents["patent_id"].astype(str),
            eng.patents["publication_date"].astype(str).map(parse_iso_date_str)
            if "publication_date" in eng.patents.columns
            else [None] * len(eng.patents),
        )
    )
    temporal_queries: List[Dict] = []
    skipped_no_cutoff = 0
    skipped_no_precutoff_rel = 0
    total_raw_rels = 0
    total_precutoff_rels = 0

    for q in target_queries:
        cutoff_dt = parse_iso_date_str(q.get("cutoff_date") or q.get("filing_date") or q.get("priority_date"))
        if cutoff_dt is None:
            skipped_no_cutoff += 1
            continue
        raw_rels = [str(r) for r in q.get("relevant_ids", [])]
        total_raw_rels += len(raw_rels)
        pre_rels = [
            rid for rid in raw_rels
            if pid_to_pub.get(rid) is not None and pid_to_pub[rid] <= cutoff_dt
        ]
        total_precutoff_rels += len(pre_rels)
        if not pre_rels:
            skipped_no_precutoff_rel += 1
            continue
        temporal_queries.append(q)

    if not temporal_queries:
        raise ValueError(
            "No temporal evaluation queries have both a valid cutoff_date and at least one "
            "relevant document published on or before cutoff_date."
        )

    pipelines = [
        ("BM25 (Lexical)", "lexical_only", 1.0),
        ("SBERT (Dense)", "semantic_only", 0.0),
        ("Hybrid Convex (a=0.4)", "hybrid_weighted", 0.4),
        ("Hybrid RRF (k=60)", "hybrid_rrf", 0.5),
    ]

    rows: List[Dict] = []
    temporal_bm25_aps: List[float] = []
    sig_entries: List[Optional[Dict]] = []
    per_query_audit: List[Dict] = []

    for regime_label, enforce_flag in [
        ("Temporal Cutoff Enforced (pub <= cutoff)", True),
        ("Unfiltered Baseline (May Leak Future Pubs)", False),
    ]:
        for idx_p, (m_label, mode_key, lex_w) in enumerate(pipelines):
            summ, pq_rows, aps = _evaluate_query_set(
                eng,
                temporal_queries,
                mode=mode_key,
                lexical_weight=lex_w,
                eval_top_k=50,
                deduplicate_families=deduplicate_families,
                enforce_temporal_cutoff=enforce_flag,
                date_basis=date_basis,
                include_undated=include_undated,
            )
            ci = compute_bootstrap_ci(aps, n_bootstrap=n_bootstrap, seed=seed)
            if enforce_flag and idx_p == 0:
                temporal_bm25_aps = aps
                sig_entry = None
                delta_ci_lbl = "-"
            elif enforce_flag:
                sig_entry = compute_paired_significance(aps, temporal_bm25_aps, seed=seed)
                delta_ci_lbl = compute_paired_bootstrap_ci(aps, temporal_bm25_aps, n_bootstrap=n_bootstrap, seed=seed)["formatted_delta"]
            else:
                sig_entry = None
                delta_ci_lbl = "-"

            if enforce_flag:
                sig_entries.append(sig_entry)

            rows.append({
                "Regime": regime_label,
                "Method": m_label,
                "Queries": len(temporal_queries),
                "Date_Basis": date_basis,
                "MAP": round(summ["MAP"], 4),
                "MAP_95CI": ci["formatted"],
                "MRR": round(summ["MRR"], 4),
                "P@10": round(summ["P@10"], 4),
                "Recall@10": round(summ["Recall@10"], 4),
                "nDCG@10": round(summ["nDCG@10"], 4),
                "VMRR@10 (%)": summ["VMRR@10 (%)"],
                "Future_Leakage_Count": int(summ["Future_Leakage_Count"]),
                "Delta_MAP_vs_BM25_95CI": delta_ci_lbl,
                "Raw_p_vs_BM25": sig_entry["label"] if sig_entry else ("Baseline" if enforce_flag and idx_p == 0 else "-"),
            })
            if enforce_flag and m_label == "Hybrid RRF (k=60)":
                per_query_audit = pq_rows

    # Holm correction for the enforced-cutoff challenger pipelines vs BM25
    enforced_chall_p = [s["primary_p"] if s is not None else None for s in sig_entries[1:]]
    holm_c = apply_multiple_comparison_correction(enforced_chall_p, method="holm")
    for c_i, h_res in enumerate(holm_c):
        rows[c_i + 1]["Holm_Adj_p"] = h_res["label"]
    rows[0]["Holm_Adj_p"] = "Baseline"
    for r in rows[len(pipelines):]:
        r["Holm_Adj_p"] = "-"

    df_temporal = pd.DataFrame(rows)
    prov = eng.get_corpus_provenance_summary()
    audit_payload = {
        "date_basis": date_basis,
        "include_undated": include_undated,
        "queries_evaluated": len(temporal_queries),
        "queries_skipped_no_cutoff": skipped_no_cutoff,
        "queries_skipped_no_precutoff_relevant": skipped_no_precutoff_rel,
        "total_raw_relevant_docs": total_raw_rels,
        "pre_cutoff_eligible_relevant_docs": total_precutoff_rels,
        "post_cutoff_relevant_docs_excluded": total_raw_rels - total_precutoff_rels,
        "enforced_max_future_leakage": int(
            df_temporal[df_temporal["Regime"].str.startswith("Temporal")]["Future_Leakage_Count"].max()
        ),
        "unfiltered_max_future_leakage": int(
            df_temporal[df_temporal["Regime"].str.startswith("Unfiltered")]["Future_Leakage_Count"].max()
        ),
        "corpus_is_synthetic": prov["synthetic_records"] > 0,
    }

    os.makedirs(results_dir, exist_ok=True)
    df_temporal.to_csv(os.path.join(results_dir, "temporal_evaluation.csv"), index=False)
    with open(os.path.join(results_dir, "temporal_evaluation_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit_payload, f, indent=2)

    return {
        "summary_df": df_temporal,
        "audit": audit_payload,
        "per_query_audit": per_query_audit,
    }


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
