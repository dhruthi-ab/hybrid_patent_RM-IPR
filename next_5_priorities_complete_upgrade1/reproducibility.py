"""Research Reproducibility, Dataset Versioning, Experiment Configs & Bootstrap CI Module (Priority 5).

Provides:
1. Deterministic global seeding (`set_global_seed`) across `random`, `numpy`, and `torch`.
2. SHA-256 dataset & artifact versioning (`compute_file_sha256`, `build_dataset_version_manifest`).
3. Versioned JSON experiment config loader (`load_experiment_config`).
4. Seeded non-parametric bootstrap 95% confidence intervals (`compute_bootstrap_ci`,
   `compute_paired_bootstrap_ci`) for retrieval metrics and paired deltas.
5. Full experiment run manifest export (`write_run_manifest`).
"""

from datetime import datetime, timezone
import hashlib
import json
import os
import platform
import random
import subprocess
from typing import Dict, List, Optional

import numpy as np


def set_global_seed(seed: int = 42) -> int:
    """Fix PRNG seeds across Python, NumPy, and PyTorch for reproducible runs."""
    seed_int = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed_int)
    random.seed(seed_int)
    np.random.seed(seed_int)
    try:
        import torch

        torch.manual_seed(seed_int)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_int)
        if hasattr(torch, "use_deterministic_algorithms"):
            try:
                torch.use_deterministic_algorithms(False)
            except Exception:
                pass
    except ImportError:
        pass
    return seed_int


def compute_file_sha256(path: str) -> str:
    """Return hex SHA-256 checksum for a file, or empty string if missing."""
    if not path or not os.path.exists(path) or not os.path.isfile(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_dataset_version_manifest(paths: List[str], base_dir: Optional[str] = None) -> Dict[str, Dict]:
    """Compute SHA-256 fingerprints and byte sizes for dataset and config files."""
    manifest: Dict[str, Dict] = {}
    for p in paths:
        abs_p = p if os.path.isabs(p) else os.path.join(base_dir or ".", p)
        if os.path.exists(abs_p) and os.path.isfile(abs_p):
            manifest[p] = {
                "exists": True,
                "sha256": compute_file_sha256(abs_p),
                "size_bytes": int(os.path.getsize(abs_p)),
            }
        else:
            manifest[p] = {
                "exists": False,
                "sha256": "",
                "size_bytes": 0,
            }
    return manifest


def load_experiment_config(config_path: str) -> Dict:
    """Load and validate an experiment JSON configuration file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Experiment config not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    defaults = {
        "experiment_id": "default_experiment",
        "seed": 42,
        "corpus_path": "data/patents_real_benchmark.csv",
        "queries_path": "data/benchmark_queries.json",
        "qrels_path": "",
        "claim_eval_path": "data/claim_mapping_validation_dataset.json",
        "results_dir": "results",
        "base_model": "sentence-transformers/all-MiniLM-L6-v2",
        "patent_model_candidates": [
            ["Domain-Adapted Patent SBERT (Local Fine-Tuned)", "models/patent_hybrid_finetuned"],
            ["PatentSBERTa (AI-Growth-Lab)", "AI-Growth-Lab/PatentSBERTa"],
        ],
        "cross_encoder_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "rrf_k": 60,
        "rerank_top_candidates": 20,
        "rerank_batch_size": 32,
        "rerank_strategy": "adaptive_margin",
        "bootstrap_resamples": 1000,
        "confidence_level": 0.95,
        "deduplicate_families": False,
    }
    merged = dict(defaults)
    merged.update(cfg)
    merged["config_path"] = config_path
    merged["config_sha256"] = compute_file_sha256(config_path)
    return merged


def compute_bootstrap_ci(
    values: List[float],
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict:
    """Compute seeded non-parametric bootstrap confidence interval for the sample mean."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0, "formatted": "0.0000 [0.0000, 0.0000]"}
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n == 1 or np.allclose(arr, arr[0]):
        return {
            "mean": round(mean_val, 4),
            "std": round(std_val, 4),
            "ci_low": round(mean_val, 4),
            "ci_high": round(mean_val, 4),
            "n": int(n),
            "formatted": f"{mean_val:.4f} [{mean_val:.4f}, {mean_val:.4f}]",
        }

    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(max(10, int(n_bootstrap)), dtype=np.float64)
    for b in range(len(boot_means)):
        sample_idx = rng.integers(0, n, size=n)
        boot_means[b] = np.mean(arr[sample_idx])

    alpha = 1.0 - float(confidence)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "mean": round(mean_val, 4),
        "std": round(std_val, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "n": int(n),
        "formatted": f"{mean_val:.4f} [{lo:.4f}, {hi:.4f}]",
    }


def compute_paired_bootstrap_ci(
    vec_challenger: List[float],
    vec_baseline: List[float],
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict:
    """Compute paired bootstrap confidence interval for mean(challenger - baseline)."""
    a = np.asarray(vec_challenger, dtype=np.float64)
    b = np.asarray(vec_baseline, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError(f"Paired vectors must have equal length, got {len(a)} and {len(b)}")
    diff = (a - b).tolist()
    res = compute_bootstrap_ci(diff, n_bootstrap=n_bootstrap, confidence=confidence, seed=seed)
    sign_prefix = "+" if res["mean"] >= 0 else ""
    res["formatted_delta"] = f"{sign_prefix}{res['mean']:.4f} [{res['ci_low']:.4f}, {res['ci_high']:.4f}]"
    return res


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out
    except Exception:
        return "unavailable"


def _get_package_versions() -> Dict[str, str]:
    pkgs = {}
    for mod_name in ("numpy", "pandas", "scipy", "sklearn", "torch", "sentence_transformers", "rank_bm25"):
        try:
            mod = __import__(mod_name)
            pkgs[mod_name] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            pkgs[mod_name] = "unavailable"
    return pkgs


def write_run_manifest(
    run_id: str,
    config: Dict,
    dataset_manifest: Dict,
    output_files: List[str],
    metrics_summary: Dict,
    out_path: str,
) -> str:
    """Persist a full reproducible experiment run manifest with software, data, and output hashes."""
    output_hashes = {
        p: compute_file_sha256(p)
        for p in output_files
        if os.path.exists(p)
    }
    manifest = {
        "run_id": run_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(config.get("seed", 42)),
        "git_commit": _get_git_commit(),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "packages": _get_package_versions(),
        },
        "experiment_config": config,
        "dataset_versions": dataset_manifest,
        "output_artifacts_sha256": output_hashes,
        "metrics_summary": metrics_summary,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return out_path
