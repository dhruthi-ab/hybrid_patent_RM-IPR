"""Large-Collection Scalability, Vector Index & Latency Benchmark (Priority 5).

Tests indexing time, memory usage (embeddings, vector index, and process RSS via psutil),
query latency (mean, p50, p95, QPS), and retrieval quality (Recall@10, MRR, nDCG@10,
and IVF-Flat vs Exact top-10 overlap) across progressively larger corpora:
- Authentic unique-record mode (`allow_duplication=False`): e.g. 1,000 -> 2,500 -> 5,000 HUPD records
- Large-scale stress mode (`--stress-100k`): 1,000 -> 10,000 -> 50,000 -> 100,000 records
  (explicitly labeled `SCALE_STRESS_TEST_CORPUS`; never used for real-world accuracy claims).
"""

import argparse
import gc
import json
import os
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import psutil

from evaluator import compute_ndcg_at_k, compute_reciprocal_rank
from search_engine import (
    HybridPatentSearch,
    ScalableVectorIndex,
    load_patent_csv,
    resolve_patent_source_files,
)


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


def _get_process_rss_mb() -> float:
    """Return current process Resident Set Size (RSS) in megabytes."""
    proc = psutil.Process(os.getpid())
    return round(proc.memory_info().rss / (1024 * 1024), 2)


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
                c["is_synthetic"] = True
                c["data_provenance"] = "scale_stress_test_expansion"
            chunks.append(c)
        sub = pd.concat(chunks, ignore_index=True).head(target_size).copy()
        origin = f"scale_stress_expanded_from_{len(df)}_base"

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
    vector_index_backend: str = "auto",
) -> pd.DataFrame:
    """Measure indexing, memory (RSS + index), query latency, and exact/IVF agreement across collection sizes."""
    if sizes is None:
        sizes = [1000, 2500, 5000]
    q_list = queries or SAMPLE_BENCHMARK_QUERIES

    tmp_dir = tempfile.mkdtemp()
    rows: List[Dict] = []

    for sz in sizes:
        scaled_csv = os.path.join(tmp_dir, f"corpus_{sz}.csv")
        origin = build_scaled_corpus_csv(base_csv, sz, scaled_csv, allow_duplication=allow_duplication)

        gc.collect()
        rss_before = _get_process_rss_mb()
        t_idx0 = time.perf_counter()
        eng = HybridPatentSearch(
            csv_path=scaled_csv,
            cache_dir=os.path.join(tmp_dir, f"cache_{sz}"),
            enable_cross_encoder=include_cross_encoder,
            index_sections=index_sections,
            vector_index_backend=vector_index_backend,
            compute_pca=False,
        )
        index_build_ms = (time.perf_counter() - t_idx0) * 1000.0
        rss_after = _get_process_rss_mb()
        emb_mb = round(eng.embeddings.nbytes / (1024 * 1024), 2) if eng.embeddings is not None else 0.0

        # Exact reference top-10 IDs for measuring ANN retrieval agreement when IVF/FAISS is active
        exact_idx = ScalableVectorIndex(eng.embeddings, backend="exact_numpy")
        exact_top10_by_q: Dict[str, set] = {}
        for q in q_list:
            q_emb = eng.encode_query(q)
            sims = exact_idx.score_subset(q_emb)
            top_pos = np.argsort(-sims)[:10]
            exact_top10_by_q[q] = set(eng.patents["patent_id"].iloc[top_pos].astype(str).tolist())

        modes = [
            ("BM25 (Lexical)", "lexical_only", 1.0, "fixed_top_k", 20, 512),
            (f"Dense SBERT ({eng.vector_index.backend})", "semantic_only", 0.0, "fixed_top_k", 20, 512),
            (f"Hybrid Convex ({eng.vector_index.backend})", "hybrid_weighted", 0.3, "fixed_top_k", 20, 512),
            (f"Hybrid RRF ({eng.vector_index.backend})", "hybrid_rrf", 0.5, "fixed_top_k", 20, 512),
        ]
        if include_cross_encoder and eng._cross_encoder is not None:
            modes.append(("Cross-Encoder (Adaptive M<=12, batch=32)", "neural_rerank", 0.3, "adaptive_margin", 12, 256))

        for m_label, m_key, lw, strat, m_cand, m_len in modes:
            latencies = []
            exact_overlaps = []
            for q in q_list:
                t0 = time.perf_counter()
                res_df, _ = eng.search(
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
                ret_ids = set(res_df["patent_id"].astype(str).tolist()) if not res_df.empty else set()
                exact_overlaps.append(len(ret_ids.intersection(exact_top10_by_q[q])) / 10.0)

            mean_ms = float(np.mean(latencies))
            p50_ms = float(np.percentile(latencies, 50))
            p95_ms = float(np.percentile(latencies, 95))
            qps = round(1000.0 / max(0.01, mean_ms), 2)

            rows.append({
                "Collection_Size": int(sz),
                "Collection_Origin": origin,
                "Unique_Patent_IDs": int(eng.patents["patent_id"].nunique()),
                "Vector_Index_Backend": eng.vector_index.backend,
                "Vector_Index_Clusters": int(eng.vector_index.n_clusters),
                "Vector_Index_Build_ms": eng.vector_index.build_ms,
                "Indexed_Fields": "all_sections" if index_sections else "whole_document",
                "Index_Build_ms": round(index_build_ms, 1),
                "Embedding_Memory_MB": emb_mb,
                "Vector_Index_Memory_MB": eng.vector_index.index_memory_mb,
                "Process_RSS_MB": rss_after,
                "RSS_Delta_MB": round(max(0.0, rss_after - rss_before), 2),
                "Retrieval_Mode": m_label,
                "Mean_Latency_ms": round(mean_ms, 2),
                "P50_Latency_ms": round(p50_ms, 2),
                "P95_Latency_ms": round(p95_ms, 2),
                "Throughput_QPS": qps,
                "Exact_Dense_Top10_Overlap": round(float(np.mean(exact_overlaps)), 4),
            })

    out_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    return out_df


def run_large_scale_stress_benchmark(
    base_csv: str = "data/patents_verified_hupd_5k.csv",
    benchmark_csv: str = "data/patents_real_benchmark.csv",
    queries_path: str = "data/benchmark_queries.json",
    sizes: Optional[List[int]] = None,
    out_csv: str = "results/scale_benchmark_100k.csv",
    seed: int = 42,
) -> pd.DataFrame:
    """Benchmark BM25, Exact Dense, and Scalable IVF-Flat at 1k, 10k, 50k, and 100k documents.

    Measures indexing time, memory usage (embedding + vector index + process RSS), query latency,
    and retrieval quality (Recall@10, MRR, nDCG@10) on planted target patents embedded in the large corpus.
    """
    if sizes is None:
        sizes = [1000, 10000, 50000, 100000]

    # Load base corpus (HUPD if available, else benchmark_csv) and plant 10 held-out test queries for quality tracking
    src_csv = base_csv if resolve_patent_source_files(base_csv) else benchmark_csv
    base_df = load_patent_csv(src_csv).drop_duplicates(subset=["patent_id"]).reset_index(drop=True)
    bench_df = load_patent_csv(benchmark_csv)
    with open(queries_path, "r", encoding="utf-8") as f:
        all_q = json.load(f)
    eval_queries = [q for q in all_q if q.get("split") == "test"][:10]
    planted_ids = {rid for q in eval_queries for rid in q.get("relevant_ids", [])}
    planted_df = bench_df[bench_df["patent_id"].astype(str).isin(planted_ids)].copy()
    planted_df["is_synthetic"] = "True"

    # Encode unique base + planted texts once so 100k stress scaling runs deterministically and memory-safely
    probe_eng = HybridPatentSearch(
        csv_path=benchmark_csv,
        enable_cross_encoder=False,
        index_sections=False,
        compute_pca=False,
    )
    model = probe_eng.model
    del probe_eng
    gc.collect()

    base_sample = base_df.head(min(150, len(base_df))).copy()
    if "abstract" in base_sample.columns:
        base_sample["abstract"] = base_sample["abstract"].astype(str).str[:500]
    if "claims" in base_sample.columns:
        base_sample["claims"] = ""
    if "description" in base_sample.columns:
        base_sample["description"] = ""
    base_texts = (base_sample["title"].astype(str) + ". " + base_sample["abstract"].astype(str)).tolist()
    base_embs = model.encode(base_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    planted_texts = (planted_df["title"].astype(str) + ". " + planted_df["abstract"].astype(str)).tolist()
    planted_embs = model.encode(planted_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    rng = np.random.default_rng(int(seed))
    tmp_dir = tempfile.mkdtemp()
    rows: List[Dict] = []

    for sz in sizes:
        print(f"[Scale Benchmark] Building {sz:,}-record stress corpus...", flush=True)
        n_bg = max(0, int(sz) - len(planted_df))
        bg_indices = rng.integers(0, len(base_sample), size=n_bg)
        bg_df = base_sample.iloc[bg_indices].copy().reset_index(drop=True)
        bg_df["patent_id"] = [f"STRESS-{sz}-{i:06d}" for i in range(n_bg)]
        bg_df["is_synthetic"] = "True"
        bg_df["data_provenance"] = "scale_stress_test_corpus"

        # Add slight Gaussian jitter + renormalize so stress embeddings are distinct vectors
        noise = rng.normal(0.0, 0.03, size=(n_bg, base_embs.shape[1])).astype(np.float32)
        bg_embs = base_embs[bg_indices] + noise
        bg_embs /= np.maximum(np.linalg.norm(bg_embs, axis=1, keepdims=True), 1e-12)

        full_df = pd.concat([planted_df, bg_df], ignore_index=True)
        full_embs = np.vstack([planted_embs, bg_embs]).astype(np.float32)
        stress_csv = os.path.join(tmp_dir, f"stress_{sz}.csv")
        full_df[["patent_id", "title", "abstract", "claims", "cpc_class", "ipc_section", "is_synthetic", "data_provenance"]].to_csv(
            stress_csv, index=False
        )

        gc.collect()
        rss_before = _get_process_rss_mb()
        t0 = time.perf_counter()
        eng = HybridPatentSearch(
            csv_path=stress_csv,
            enable_cross_encoder=False,
            index_sections=False,
            vector_index_backend="exact_numpy",
            compute_pca=False,
            precomputed_embeddings=full_embs,
            preloaded_model=model,
        )
        base_idx_ms = (time.perf_counter() - t0) * 1000.0

        for backend_choice in ("exact_numpy", "ivf_flat"):
            if backend_choice == "ivf_flat":
                eng.vector_index = ScalableVectorIndex(full_embs, backend="ivf_flat", seed=seed)
                idx_ms = base_idx_ms + eng.vector_index.build_ms
            else:
                idx_ms = base_idx_ms
            rss_after = _get_process_rss_mb()
            emb_mb = round(eng.embeddings.nbytes / (1024 * 1024), 2)

            for m_label, m_key, lw in [
                ("BM25 (Lexical)", "lexical_only", 1.0),
                (f"Dense SBERT ({backend_choice})", "semantic_only", 0.0),
                (f"Hybrid Convex ({backend_choice})", "hybrid_weighted", 0.3),
                (f"Hybrid RRF ({backend_choice})", "hybrid_rrf", 0.5),
            ]:
                # Only run BM25 once per collection size
                if backend_choice == "ivf_flat" and m_key == "lexical_only":
                    continue

                lats = []
                r10_list = []
                mrr_list = []
                ndcg10_list = []
                for q in eval_queries:
                    rel_set = set(str(r) for r in q.get("relevant_ids", []))
                    graded_map = q.get("graded_relevance", {r: 1 for r in rel_set})
                    tq0 = time.perf_counter()
                    res_df, _ = eng.search(
                        q["query"],
                        top_k=10,
                        mode=m_key,
                        lexical_weight=lw,
                        deduplicate_families=False,
                    )
                    lats.append((time.perf_counter() - tq0) * 1000.0)
                    ret = [str(p) for p in res_df["patent_id"].tolist()] if not res_df.empty else []
                    r10_list.append(len(set(ret[:10]).intersection(rel_set)) / max(1, len(rel_set)))
                    mrr_list.append(compute_reciprocal_rank(ret, rel_set))
                    ndcg10_list.append(compute_ndcg_at_k(ret, graded_map, k=10))

                mean_ms = float(np.mean(lats))
                rows.append({
                    "Collection_Size": int(len(full_df)),
                    "Corpus_Type": "SCALE_STRESS_TEST_CORPUS",
                    "Vector_Index_Backend": eng.vector_index.backend,
                    "Vector_Index_Clusters": int(eng.vector_index.n_clusters),
                    "Vector_Index_nProbe": int(eng.vector_index.n_probe),
                    "Vector_Index_Build_ms": eng.vector_index.build_ms,
                    "Total_Index_Build_ms": round(idx_ms, 1),
                    "Embedding_Memory_MB": emb_mb,
                    "Vector_Index_Memory_MB": eng.vector_index.index_memory_mb,
                    "Process_RSS_MB": rss_after,
                    "RSS_Delta_MB": round(max(0.0, rss_after - rss_before), 2),
                    "Retrieval_Mode": m_label,
                    "Mean_Latency_ms": round(mean_ms, 2),
                    "P50_Latency_ms": round(float(np.percentile(lats, 50)), 2),
                    "P95_Latency_ms": round(float(np.percentile(lats, 95)), 2),
                    "Throughput_QPS": round(1000.0 / max(0.01, mean_ms), 2),
                    "Recall@10": round(float(np.mean(r10_list)), 4),
                    "MRR": round(float(np.mean(mrr_list)), 4),
                    "nDCG@10": round(float(np.mean(ndcg10_list)), 4),
                })

        del eng, full_df, full_embs, bg_df, bg_embs, noise
        gc.collect()
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"[Scale Benchmark] Completed {sz:,} records.", flush=True)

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
    parser.add_argument("--stress-100k", action="store_true", help="Run 1k/10k/50k/100k stress benchmark comparing exact vs IVF-Flat.")
    args = parser.parse_args()

    if args.stress_100k:
        df_res = run_large_scale_stress_benchmark(base_csv=args.base_csv)
    else:
        df_res = run_scale_benchmark(
            base_csv=args.base_csv,
            sizes=args.sizes,
            include_cross_encoder=not args.no_cross_encoder,
            index_sections=args.index_sections,
        )
    print(df_res.to_string(index=False))
