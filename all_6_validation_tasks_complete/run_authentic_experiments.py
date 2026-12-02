"""Isolated Authentic-Corpus Experiment Runner (Validation Task 2).

Runs retrieval, fusion, query refinement, Cross-Encoder optimization, and model comparison
experiments STRICTLY on authentic patent records (`data/patents_authentic_ccdv.csv` or
PatentsView/HUPD CSVs) and graded human/curated qrels, saving all outputs separately under
`results/authentic_corpus/` with zero synthetic benchmark mixing.
"""

import argparse
import json
import os
from typing import Dict, List

import pandas as pd

from evaluator import (
    _evaluate_query_set,
    _split_val_and_test,
    compute_paired_significance,
    tune_alpha_on_validation,
)
from real_benchmark import (
    compute_inter_annotator_kappa,
    merge_real_queries_with_qrels,
    verify_human_qrels_integrity,
)
from reproducibility import (
    build_dataset_version_manifest,
    compute_bootstrap_ci,
    compute_paired_bootstrap_ci,
    set_global_seed,
    write_run_manifest,
)
from query_analyzer import refine_query_for_benchmark
from search_engine import HybridPatentSearch


def run_isolated_authentic_experiments(
    csv_path: str = "data/patents_authentic_ccdv.csv",
    queries_path: str = "data/real_benchmark_queries.json",
    qrels_path: str = "data/human_qrels_real_benchmark.json",
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    out_dir: str = "results/authentic_corpus",
    min_relevant_grade: int = 2,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict:
    """Execute complete isolated benchmark suite on authentic patent records."""
    set_global_seed(seed)
    os.makedirs(out_dir, exist_ok=True)

    qrels_audit = verify_human_qrels_integrity(qrels_path=qrels_path, corpus_csv=csv_path)
    if qrels_audit["corpus_is_synthetic"]:
        raise ValueError("Refusing to run isolated authentic experiments on synthetic corpus.")
    if qrels_audit["invalid_synthetic_count"] > 0:
        raise ValueError("Refusing programmatic/synthetic relevance labels in human qrels.")

    enriched_queries = merge_real_queries_with_qrels(
        queries_path=queries_path,
        qrels_path=qrels_path,
        min_relevant_grade=min_relevant_grade,
    )
    val_q, test_q = _split_val_and_test(enriched_queries)
    kappa_info = compute_inter_annotator_kappa(qrels_path=qrels_path)

    engine = HybridPatentSearch(csv_path=csv_path, model_name=model_name, enable_cross_encoder=True)
    prov_summary = engine.get_corpus_provenance_summary()
    if prov_summary["synthetic_records"] > 0:
        raise ValueError("Search engine loaded synthetic records inside authentic-corpus runner.")

    best_alpha, sweep_df = tune_alpha_on_validation(engine, val_q, deduplicate_families=False)
    sweep_df.to_csv(os.path.join(out_dir, "authentic_alpha_sweep.csv"), index=False)

    specs = [
        ("BM25 (Okapi Lexical)", "lexical_only", 1.0, None, "fixed_top_k", 20, 512, False),
        ("SBERT (Dense MiniLM)", "semantic_only", 0.0, None, "fixed_top_k", 20, 512, False),
        (f"Hybrid Convex (a={best_alpha:.1f})", "hybrid_weighted", best_alpha, None, "fixed_top_k", 20, 512, False),
        ("Hybrid RRF (k=60)", "hybrid_rrf", 0.5, None, "fixed_top_k", 20, 512, False),
        ("Cross-Encoder Fixed-20 (Cold)", "neural_rerank", best_alpha, None, "fixed_top_k", 20, 512, False),
        ("Cross-Encoder Adaptive (M<=12, batch=32, 256 tok)", "neural_rerank", best_alpha, None, "adaptive_margin", 12, 256, False),
        ("Query Refinement + Hybrid", "hybrid_weighted", best_alpha, lambda q: refine_query_for_benchmark(q, engine), "fixed_top_k", 20, 512, False),
    ]

    summary_rows: List[Dict] = []
    metrics_by_lbl: Dict[str, Dict] = {}
    aps_by_lbl: Dict[str, List[float]] = {}
    bm25_aps: List[float] = []

    for idx, (label, mode_key, lex_w, q_fn, rr_strat, rr_cand, rr_len, rr_cache) in enumerate(specs):
        engine._ce_pair_cache.clear()
        summ, _, aps = _evaluate_query_set(
            engine,
            test_q,
            mode=mode_key,
            lexical_weight=lex_w,
            top_candidates_for_rerank=rr_cand,
            eval_top_k=50,
            query_transform=q_fn,
            deduplicate_families=False,
            rerank_strategy=rr_strat,
            rerank_batch_size=32,
            rerank_max_length=rr_len,
            use_rerank_cache=rr_cache,
        )
        metrics_by_lbl[label] = summ
        aps_by_lbl[label] = aps
        ci = compute_bootstrap_ci(aps, n_bootstrap=n_bootstrap, seed=seed)

        if idx == 0:
            bm25_aps = aps
            sig_lbl = "Baseline"
            delta_ci = "-"
        else:
            sig_lbl = compute_paired_significance(aps, bm25_aps)["label"]
            delta_ci = compute_paired_bootstrap_ci(aps, bm25_aps, n_bootstrap=n_bootstrap, seed=seed)["formatted_delta"]

        row = {"Method": label, "Split": f"test (n={len(test_q)})"}
        row.update({k: round(v, 4) for k, v in summ.items()})
        row["MAP_95CI"] = ci["formatted"]
        row["Delta_MAP_vs_BM25_95CI"] = delta_ci
        row["Wilcoxon_vs_BM25"] = sig_lbl
        row["Corpus_Status"] = qrels_audit["benchmark_grade_status"]
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(out_dir, "authentic_summary.csv"), index=False)

    # Pairwise comparisons
    pairs = [
        ("BM25 vs Dense SBERT", "BM25 (Okapi Lexical)", "SBERT (Dense MiniLM)"),
        ("BM25 vs Hybrid Convex", "BM25 (Okapi Lexical)", f"Hybrid Convex (a={best_alpha:.1f})"),
        ("BM25 vs Hybrid RRF", "BM25 (Okapi Lexical)", "Hybrid RRF (k=60)"),
        ("Hybrid Convex vs Query Refinement", f"Hybrid Convex (a={best_alpha:.1f})", "Query Refinement + Hybrid"),
        ("Cross-Encoder Fixed-20 vs Adaptive", "Cross-Encoder Fixed-20 (Cold)", "Cross-Encoder Adaptive (M<=12, batch=32, 256 tok)"),
    ]
    pw_rows = []
    for title, la, lb in pairs:
        sig = compute_paired_significance(aps_by_lbl[lb], aps_by_lbl[la])
        d_ci = compute_paired_bootstrap_ci(aps_by_lbl[lb], aps_by_lbl[la], n_bootstrap=n_bootstrap, seed=seed)
        pw_rows.append({
            "Comparison": title,
            "Baseline": la,
            "Challenger": lb,
            "Baseline_MAP": round(metrics_by_lbl[la]["MAP"], 4),
            "Challenger_MAP": round(metrics_by_lbl[lb]["MAP"], 4),
            "Delta_MAP_95CI": d_ci["formatted_delta"],
            "Baseline_nDCG10": round(metrics_by_lbl[la]["nDCG@10"], 4),
            "Challenger_nDCG10": round(metrics_by_lbl[lb]["nDCG@10"], 4),
            "Baseline_Latency_ms": round(metrics_by_lbl[la]["Avg Latency (ms)"], 2),
            "Challenger_Latency_ms": round(metrics_by_lbl[lb]["Avg Latency (ms)"], 2),
            "Wilcoxon_p": sig["label"],
        })
    pairwise_df = pd.DataFrame(pw_rows)
    pairwise_df.to_csv(os.path.join(out_dir, "authentic_pairwise.csv"), index=False)

    # IPC domain-level breakdown across all 10 authentic queries
    by_ipc: Dict[str, List[Dict]] = {}
    for q in enriched_queries:
        cpc_pref = str(q.get("cpc_class", ""))[:1] or "Other"
        group = "Seen-Type Computing/Elec (G/H)" if cpc_pref in ("G", "H") else "Other Tech Domains (A/B/C/F/Y)"
        by_ipc.setdefault(group, []).append(q)

    cd_rows = []
    for grp, q_sub in sorted(by_ipc.items()):
        for lbl, mk, lw in [
            ("BM25", "lexical_only", 1.0),
            ("SBERT", "semantic_only", 0.0),
            (f"Hybrid Convex (a={best_alpha:.1f})", "hybrid_weighted", best_alpha),
            ("Hybrid RRF", "hybrid_rrf", 0.5),
        ]:
            s_cd, _, _ = _evaluate_query_set(engine, q_sub, mode=mk, lexical_weight=lw, eval_top_k=50)
            cd_rows.append({
                "Domain_Group": grp,
                "Queries": len(q_sub),
                "Method": lbl,
                "MAP": round(s_cd["MAP"], 4),
                "MRR": round(s_cd["MRR"], 4),
                "Recall@10": round(s_cd["Recall@10"], 4),
                "Graded_nDCG@10": round(s_cd["nDCG@10"], 4),
            })
    cd_df = pd.DataFrame(cd_rows)
    cd_df.to_csv(os.path.join(out_dir, "authentic_cross_domain.csv"), index=False)

    prov_out = {
        "corpus_provenance": prov_summary,
        "qrels_audit": qrels_audit,
        "inter_annotator_kappa": kappa_info,
        "val_queries": len(val_q),
        "test_queries": len(test_q),
        "best_alpha": best_alpha,
        "is_synthetic_benchmark": False,
    }
    with open(os.path.join(out_dir, "authentic_provenance.json"), "w", encoding="utf-8") as f:
        json.dump(prov_out, f, indent=2)

    ds_manifest = build_dataset_version_manifest([csv_path, queries_path, qrels_path])
    out_files = [
        os.path.join(out_dir, fn)
        for fn in (
            "authentic_alpha_sweep.csv",
            "authentic_summary.csv",
            "authentic_pairwise.csv",
            "authentic_cross_domain.csv",
            "authentic_provenance.json",
        )
    ]
    manifest_p = write_run_manifest(
        run_id="authentic_corpus_isolated",
        config={"corpus_path": csv_path, "queries_path": queries_path, "qrels_path": qrels_path, "model": model_name, "seed": seed},
        dataset_manifest=ds_manifest,
        output_files=out_files,
        metrics_summary={"best_alpha": best_alpha, "corpus_records": len(engine.patents), "test_queries": len(test_q)},
        out_path=os.path.join(out_dir, "run_manifest_authentic.json"),
    )

    return {
        "out_dir": out_dir,
        "manifest_path": manifest_p,
        "summary_df": summary_df,
        "pairwise_df": pairwise_df,
        "cross_domain_df": cd_df,
        "provenance": prov_out,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run isolated authentic-corpus experiments.")
    parser.add_argument("--csv", default="data/patents_authentic_ccdv.csv")
    parser.add_argument("--queries", default="data/real_benchmark_queries.json")
    parser.add_argument("--qrels", default="data/human_qrels_real_benchmark.json")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--out-dir", default="results/authentic_corpus")
    args = parser.parse_args()
    res = run_isolated_authentic_experiments(
        csv_path=args.csv,
        queries_path=args.queries,
        qrels_path=args.qrels,
        model_name=args.model,
        out_dir=args.out_dir,
    )
    print(f"Isolated authentic-corpus experiments finished -> {res['out_dir']}")
    print(res["summary_df"][["Method", "MAP", "MAP_95CI", "nDCG@10", "Avg Latency (ms)", "Corpus_Status"]].to_string(index=False))
