"""Large-Collection Scalability & Latency Benchmark (Validation Task 5).

Tests indexing time, embedding memory footprint, query latency (mean, p50, p95), and
throughput (queries/sec) across larger patent collection sizes (e.g. 350 -> 1,000 -> 2,500 -> 5,000)
using authentic patent records or an optional user-supplied large USPTO/HUPD CSV.
"""

import argparse
import os
import tempfile
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from search_engine import HybridPatentSearch, load_patent_csv, resolve_patent_data_path


SAMPLE_BENCHMARK_QUERIES = [
    "fuel cell cathode exhaust gas conditioning and liquid barrier membrane",
    "semiconductor wafer gate oxide thickness and epitaxial substrate manufacturing",
    "network security encryption with embedded message integrity verification",
    "intravascular surgical catheter and laparoscopic end effector tissue clamp",
    "passive optical network branch monitoring and light polarization modulation",
    "radio frequency transponder tag rectifier circuit and diversity receiver",
    "neural network image segmentation foreground detection and 3d imaging",
    "internal combustion engine hydrogen injection and exhaust heat recovery",
]


def build_scaled_corpus_csv(
    base_csv: str,
    target_size: int,
    out_csv: str,
    allow_duplication: bool = False,
) -> str:
    """Create a unique patent collection slice of size `target_size` from `base_csv` (never duplicates by default)."""
    df = load_patent_csv(base_csv)
    df = df.drop_duplicates(subset=["patent_id"]).drop_duplicates(subset=["abstract"]).reset_index(drop=True)
    if target_size <= len(df):
        sub = df.head(target_size).copy()
        origin = f"unique_authentic_records_{target_size}"
    elif not allow_duplication:
        raise ValueError(
            f"Requested target_size={target_size} exceeds unique available records ({len(df)}) in '{base_csv}'. "
            "Supply a larger authentic dataset (e.g. data/patents_verified_hupd_5k.csv) instead of duplicating records."
        )
    else:
        reps = (target_size // len(df)) + 1
        chunks = []
        for r in range(reps):
            c = df.copy()
            if r > 0:
                c["patent_id"] = c["patent_id"].astype(str) + f"_S{r}"
            chunks.append(c)
        sub = pd.concat(chunks, ignore_index=True).head(target_size).copy()
        origin = f"scaled_from_{len(df)}_base"

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    sub.to_csv(out_csv, index=False)
    return origin


def run_scale_benchmark(
    base_csv: str = "data/patents_verified_hupd_5k.csv",
    sizes: Optional[List[int]] = None,
    queries: Optional[List[str]] = None,
    out_csv: str = "results/scale_benchmark.csv",
    include_cross_encoder: bool = True,
    allow_duplication: bool = False,
    index_sections: bool = False,
) -> pd.DataFrame:
    """Measure indexing, memory, and per-query latency across genuinely unique collection sizes."""
    if sizes is None:
        sizes = [1000, 2500, 5000]
    q_list = queries or SAMPLE_BENCHMARK_QUERIES

    tmp_dir = tempfile.mkdtemp()
    rows: List[Dict] = []

    for sz in sizes:
        scaled_csv = os.path.join(tmp_dir, f"corpus_{sz}.csv")
        origin = build_scaled_corpus_csv(base_csv, sz, scaled_csv, allow_duplication=allow_duplication)

        t_idx0 = time.perf_counter()
        eng = HybridPatentSearch(
            csv_path=scaled_csv,
            cache_dir=os.path.join(tmp_dir, f"cache_{sz}"),
            enable_cross_encoder=include_cross_encoder,
            index_sections=index_sections,
        )
        index_build_ms = (time.perf_counter() - t_idx0) * 1000.0
        emb_mb = round(eng.embeddings.nbytes / (1024 * 1024), 2) if eng.embeddings is not None else 0.0

        modes = [
            ("BM25 (Lexical)", "lexical_only", 1.0, "fixed_top_k", 20, 512),
            ("Dense SBERT", "semantic_only", 0.0, "fixed_top_k", 20, 512),
            ("Hybrid Convex", "hybrid_weighted", 0.3, "fixed_top_k", 20, 512),
            ("Hybrid RRF", "hybrid_rrf", 0.5, "fixed_top_k", 20, 512),
        ]
        if include_cross_encoder and eng._cross_encoder is not None:
            modes.append(("Cross-Encoder (Adaptive M<=12, batch=32)", "neural_rerank", 0.3, "adaptive_margin", 12, 256))

        # Warm up query embedding cache slightly? No, test cold unique queries cleanly
        for m_label, m_key, lw, strat, m_cand, m_len in modes:
            latencies = []
            for q in q_list:
                t0 = time.perf_counter()
                eng.search(
                    q,
                    top_k=10,
                    mode=m_key,
                    lexical_weight=lw,
                    top_candidates_for_rerank=m_cand,
                    rerank_strategy=strat,
                    rerank_batch_size=32,
                    rerank_max_length=m_len,
                    use_rerank_cache=False,
                    deduplicate_families=False,
                )
                latencies.append((time.perf_counter() - t0) * 1000.0)

            mean_ms = float(np.mean(latencies))
            p50_ms = float(np.percentile(latencies, 50))
            p95_ms = float(np.percentile(latencies, 95))
            qps = round(1000.0 / max(0.01, mean_ms), 2)

            rows.append({
                "Collection_Size": int(sz),
                "Collection_Origin": origin,
                "Unique_Patent_IDs": int(eng.patents["patent_id"].nunique()),
                "Indexed_Fields": "all_sections" if index_sections else "whole_document",
                "Index_Build_ms": round(index_build_ms, 1),
                "Embedding_Memory_MB": emb_mb,
                "Retrieval_Mode": m_label,
                "Mean_Latency_ms": round(mean_ms, 2),
                "P50_Latency_ms": round(p50_ms, 2),
                "P95_Latency_ms": round(p95_ms, 2),
                "Throughput_QPS": qps,
            })

    out_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    return out_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run patent collection scalability benchmark.")
    parser.add_argument("--base-csv", default="data/patents_verified_hupd_5k.csv")
    parser.add_argument("--sizes", nargs="+", type=int, default=[1000, 2500, 5000])
    parser.add_argument("--no-cross-encoder", action="store_true")
    parser.add_argument("--index-sections", action="store_true")
    args = parser.parse_args()

    df_res = run_scale_benchmark(
        base_csv=args.base_csv,
        sizes=args.sizes,
        include_cross_encoder=not args.no_cross_encoder,
        index_sections=args.index_sections,
    )
    print(df_res.to_string(index=False))
