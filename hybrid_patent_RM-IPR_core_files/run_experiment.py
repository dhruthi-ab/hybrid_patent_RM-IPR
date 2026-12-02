"""Deterministic Experiment Runner for Reproducible Patent Retrieval Research (Priority 5).

Usage:
    python run_experiment.py --config configs/experiment_default.json
"""

import argparse
import json
import os

from claim_mapper import evaluate_claim_mapping_pipeline
from evaluator import (
    benchmark_cross_encoder_optimization,
    compare_embedding_models_identically,
    evaluate_real_benchmark,
    run_comprehensive_research_suite,
)
from reproducibility import (
    build_dataset_version_manifest,
    load_experiment_config,
    set_global_seed,
    write_run_manifest,
)
from search_engine import HybridPatentSearch


def execute_reproducible_run(config_path: str = "configs/experiment_default.json") -> dict:
    """Run all configured retrieval, claim validation, model comparison, and latency experiments."""
    cfg = load_experiment_config(config_path)
    seed = set_global_seed(int(cfg.get("seed", 42)))
    results_dir = cfg.get("results_dir", "results")
    os.makedirs(results_dir, exist_ok=True)

    dataset_paths = [
        p
        for p in (
            cfg.get("corpus_path"),
            cfg.get("queries_path"),
            cfg.get("authentic_corpus_path"),
            cfg.get("authentic_queries_path"),
            cfg.get("authentic_qrels_path"),
            cfg.get("qrels_path"),
            cfg.get("claim_eval_path"),
        )
        if p
    ]
    dataset_manifest = build_dataset_version_manifest(dataset_paths)

    # 1. Core Benchmark & Cross-Domain Suite (with 95% Bootstrap CIs)
    suite = run_comprehensive_research_suite(
        csv_path=cfg["corpus_path"],
        benchmark_queries_path=cfg["queries_path"],
        results_dir=results_dir,
        base_model_name=cfg["base_model"],
        deduplicate_families=bool(cfg.get("deduplicate_families", False)),
    )

    # 2. Authentic Patent Corpus Benchmark (Priority 1)
    auth_csv = cfg.get("authentic_corpus_path") or (
        cfg["corpus_path"] if "authentic" in str(cfg["corpus_path"]) else ""
    )
    auth_q = cfg.get("authentic_queries_path") or cfg.get("qrels_path") and cfg["queries_path"]
    auth_qrels = cfg.get("authentic_qrels_path") or cfg.get("qrels_path")
    real_res = None
    if auth_csv and auth_q and auth_qrels and all(os.path.exists(p) for p in (auth_csv, auth_q, auth_qrels)):
        real_res = evaluate_real_benchmark(
            csv_path=auth_csv,
            queries_path=auth_q,
            qrels_path=auth_qrels,
            model_name=cfg["base_model"],
            results_dir=results_dir,
            n_bootstrap=int(cfg.get("bootstrap_resamples", 1000)),
            seed=seed,
        )

    # 3. Claim-Element Mapping Validation (Priority 2)
    claim_eval_res = None
    claim_path = cfg.get("claim_eval_path", "data/claim_mapping_validation_dataset.json")
    if os.path.exists(claim_path):
        base_eng = HybridPatentSearch(
            csv_path=cfg["corpus_path"],
            model_name=cfg["base_model"],
            enable_cross_encoder=False,
        )
        claim_eval_res = evaluate_claim_mapping_pipeline(
            claim_path,
            base_eng.model,
            seed=seed,
        )
        claim_out_path = os.path.join(results_dir, "claim_mapping_validation_report.json")
        with open(claim_out_path, "w", encoding="utf-8") as f:
            json.dump(
                {k: v for k, v in claim_eval_res.items() if k != "scored_rows"},
                f,
                indent=2,
            )

    # 4. Identical-Condition Model Comparison (Priority 3)
    model_specs = [tuple(pair) for pair in cfg.get("patent_model_candidates", [])]
    model_comp_df = compare_embedding_models_identically(
        csv_path=cfg["corpus_path"],
        benchmark_queries_path=cfg["queries_path"],
        model_specs=model_specs or None,
        results_dir=results_dir,
        deduplicate_families=bool(cfg.get("deduplicate_families", False)),
        n_bootstrap=int(cfg.get("bootstrap_resamples", 1000)),
        seed=seed,
    )

    # 5. Cross-Encoder Latency Optimization Benchmark (Priority 4)
    ce_lat_df = benchmark_cross_encoder_optimization(
        csv_path=cfg["corpus_path"],
        benchmark_queries_path=cfg["queries_path"],
        results_dir=results_dir,
        n_bootstrap=int(cfg.get("bootstrap_resamples", 1000)),
        seed=seed,
    )

    output_files = [
        os.path.join(results_dir, fname)
        for fname in (
            "alpha_sweep.csv",
            "full_benchmark_summary.csv",
            "pairwise_comparisons.csv",
            "cross_domain_comparison.csv",
            "per_category_metrics.csv",
            "evaluation_provenance.json",
            "real_benchmark_summary.csv",
            "real_benchmark_audit.json",
            "claim_mapping_validation_report.json",
            "model_comparison.csv",
            "rerank_latency_benchmark.csv",
        )
    ]

    summary_payload = {
        "best_alpha_synthetic": suite["best_alpha"],
        "real_benchmark_best_alpha": real_res["best_alpha"] if real_res else None,
        "claim_validation_accuracy": claim_eval_res["accuracy"] if claim_eval_res else None,
        "claim_validation_macro_f1": claim_eval_res["macro_f1"] if claim_eval_res else None,
        "claim_validation_oof_calibrator_acc": (
            claim_eval_res["cv_calibration"]["oof_calibrator_accuracy"] if claim_eval_res else None
        ),
        "models_evaluated": int((model_comp_df["Status"] == "evaluated").sum()) if not model_comp_df.empty else 0,
        "rerank_configs_benchmarked": int(len(ce_lat_df)),
    }

    run_id = str(cfg.get("experiment_id", "default_run"))
    manifest_path = os.path.join(results_dir, f"run_manifest_{run_id}.json")
    write_run_manifest(
        run_id=run_id,
        config=cfg,
        dataset_manifest=dataset_manifest,
        output_files=output_files,
        metrics_summary=summary_payload,
        out_path=manifest_path,
    )

    return {
        "manifest_path": manifest_path,
        "summary": summary_payload,
        "real_res": real_res,
        "claim_eval": claim_eval_res,
        "model_comp_df": model_comp_df,
        "ce_latency_df": ce_lat_df,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run reproducible patent retrieval benchmark suite.")
    parser.add_argument("--config", default="configs/experiment_default.json", help="Path to JSON experiment config.")
    args = parser.parse_args()
    out = execute_reproducible_run(args.config)
    print(f"Reproducible run complete. Manifest written to: {out['manifest_path']}")
    print(json.dumps(out["summary"], indent=2))
