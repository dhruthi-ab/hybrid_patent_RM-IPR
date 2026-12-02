"""Complete PatentSBERTa vs General SBERT vs Fine-Tuned Patent Model Comparison (Validation Task 4).

Evaluates all three models under identical conditions on BOTH:
1. Held-out synthetic benchmark (`data/patents_real_benchmark.csv` / `data/benchmark_queries.json`)
2. Authentic CCDV corpus (`data/patents_authentic_ccdv.csv` / `data/real_benchmark_queries.json`)

Usage:
    # Offline (evaluates cached local models + logs PatentSBERTa status if not cached):
    python run_patentsberta_comparison.py

    # Online (downloads AI-Growth-Lab/PatentSBERTa from Hugging Face and runs full comparison):
    python run_patentsberta_comparison.py --online
"""

import argparse
import json
import os
import tempfile
from typing import List, Optional, Tuple

import pandas as pd

from evaluator import compare_embedding_models_identically
from real_benchmark import merge_real_queries_with_qrels


def run_model_comparison_suite(
    online: bool = False,
    patentsberta_model: str = "AI-Growth-Lab/PatentSBERTa",
    synthetic_csv: str = "data/patents_real_benchmark.csv",
    synthetic_queries: str = "data/benchmark_queries.json",
    authentic_csv: str = "data/patents_authentic_ccdv.csv",
    authentic_queries: str = "data/real_benchmark_queries.json",
    authentic_qrels: str = "data/human_qrels_real_benchmark.json",
) -> dict:
    """Run identical-condition comparison across General SBERT, Fine-Tuned SBERT, and PatentSBERTa."""
    if online:
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"

    specs: List[Tuple[str, str]] = [
        ("General SBERT (all-MiniLM-L6-v2)", "sentence-transformers/all-MiniLM-L6-v2"),
        ("Fine-Tuned Patent SBERT (Local)", "models/patent_hybrid_finetuned"),
        ("PatentSBERTa (AI-Growth-Lab)", patentsberta_model),
    ]

    syn_df = compare_embedding_models_identically(
        csv_path=synthetic_csv,
        benchmark_queries_path=synthetic_queries,
        model_specs=specs,
        results_dir="results",
    )

    auth_df = pd.DataFrame()
    if all(os.path.exists(p) for p in (authentic_csv, authentic_queries, authentic_qrels)):
        merged = merge_real_queries_with_qrels(authentic_queries, authentic_qrels, min_relevant_grade=2)
        tmp_q_path = os.path.join(tempfile.gettempdir(), "merged_real_queries_for_cmp.json")
        with open(tmp_q_path, "w", encoding="utf-8") as f:
            json.dump(merged, f, indent=2)
        auth_df = compare_embedding_models_identically(
            csv_path=authentic_csv,
            benchmark_queries_path=tmp_q_path,
            model_specs=specs,
            results_dir="results/authentic_corpus",
        )
        # Move into distinct filename so synthetic results/authentic_corpus don't collide
        src_auth = os.path.join("results/authentic_corpus", "model_comparison.csv")
        dst_auth = os.path.join("results/authentic_corpus", "authentic_model_comparison.csv")
        if os.path.exists(src_auth):
            os.replace(src_auth, dst_auth)

    return {"synthetic_comparison_df": syn_df, "authentic_comparison_df": auth_df}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare General SBERT, Fine-Tuned SBERT, and PatentSBERTa.")
    parser.add_argument("--online", action="store_true", help="Allow Hugging Face Hub download for PatentSBERTa.")
    parser.add_argument("--patentsberta-model", default="AI-Growth-Lab/PatentSBERTa", help="HF model ID or local path.")
    args = parser.parse_args()

    out = run_model_comparison_suite(online=args.online, patentsberta_model=args.patentsberta_model)
    print("\n=== SYNTHETIC SPLIT MODEL COMPARISON ===")
    print(out["synthetic_comparison_df"][["Model", "Evaluation_Mode", "MAP", "Delta_MAP_vs_General_95CI", "Status"]].to_string(index=False))
    if not out["authentic_comparison_df"].empty:
        print("\n=== AUTHENTIC CORPUS MODEL COMPARISON ===")
        print(out["authentic_comparison_df"][["Model", "Evaluation_Mode", "MAP", "Delta_MAP_vs_General_95CI", "Status"]].to_string(index=False))
