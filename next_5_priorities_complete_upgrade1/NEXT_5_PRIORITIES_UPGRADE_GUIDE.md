# Next 5 Priorities — Complete Upgrade Bundle

This archive packages all 5 next-priority research & engineering upgrades into a single drop-in bundle:

1. **Priority 1 – Real Patent Benchmark (`real_benchmark.py`, `evaluator.py`, `data/patents_authentic_ccdv.csv`)**
   - Extracts and sanitizes 1,000 authentic patent abstracts from `ccdv/patent-classification` (`data/patents_authentic_ccdv.csv` + `.provenance.json`) with templated placeholders removed (`is_synthetic=False`).
   - Adds graded `0-3` human-reviewed qrels storage (`data/human_qrels_real_benchmark.json`), provenance validation (`verify_human_qrels_integrity()`), dual-reviewer Cohen's kappa (`compute_inter_annotator_kappa()`), graded nDCG@K (`compute_graded_ndcg_at_k()`), and an interactive Human Examiner Review Studio in `app.py`.
   - Also supports live verified ingestion from PatentsView API v1 (`PATENTSVIEW_API_KEY`) and HUPD (`HUPD/hupd`) via `download_uspto.py` and `real_benchmark.build_real_benchmark_from_sources()`.

2. **Priority 2 – Claim Mapping Validation (`data/claim_mapping_validation_dataset.json`, `claim_mapper.py`)**
   - 45 manually annotated `(element_text, passage_text, label)` pairs balanced across `Exact` (15), `Partial` (15), and `Missing` (15).
   - End-to-end validation (`evaluate_claim_mapping_pipeline()`) reporting Accuracy, Macro-F1, Weighted-F1, per-class P/R/F1, 3x3 confusion matrix, 5-fold out-of-fold calibration Brier/ECE, and misclassified pair inspection.

3. **Priority 3 – Patent-Specific Model Comparison (`evaluator.py`: `compare_embedding_models_identically()`)**
   - Evaluates General SBERT (`all-MiniLM-L6-v2`), Local Fine-Tuned Patent SBERT (`models/patent_hybrid_finetuned`), and `AI-Growth-Lab/PatentSBERTa` under identical split/corpus/fusion conditions across Dense Semantic Only, Hybrid Convex, and Hybrid RRF, explicitly recording unavailable offline status instead of silently omitting models.

4. **Priority 4 – Retrieval Optimization (`search_engine.py`, `evaluator.py`: `benchmark_cross_encoder_optimization()`)**
   - Adds adaptive Stage-1 score-margin candidate selection (`rerank_strategy="adaptive_margin"`), length-sorted batched Cross-Encoder inference (`rerank_batch_size=32`, `torch.inference_mode()`), configurable token-budget capping (`rerank_max_length=256`), and Cross-Encoder pair score caching (`_ce_pair_cache`).

5. **Priority 5 – Research Reproducibility (`reproducibility.py`, `configs/`, `run_experiment.py`)**
   - Versioned JSON experiment configs (`configs/experiment_default.json`, `configs/experiment_authentic_corpus.json`).
   - Deterministic global seeding (`set_global_seed`), SHA-256 dataset & output artifact versioning (`build_dataset_version_manifest`, `write_run_manifest`), and 95% bootstrap confidence intervals (`compute_bootstrap_ci`, `compute_paired_bootstrap_ci`).

## Quick Start
1. Extract all files into your `hybrid_patent_ai_project/` directory.
2. Install dependencies: `pip install -r requirements.txt`
3. Run tests: `python -m unittest discover -s tests -v`
4. Run reproducible experiment suite: `python run_experiment.py --config configs/experiment_default.json`
5. Launch Streamlit UI: `streamlit run app.py`
