# Complete Research Validation Phase Bundle (All 6 Tasks)

Combines all 6 research validation tasks into a single drop-in package:
1. **Task 1 — Independent Patent Relevance Annotation:** `annotation_workflow.py`, `data/annotation_blind_pack_reviewer_1.csv`, `data/annotation_blind_pack_reviewer_2.csv`
2. **Task 2 — Isolated Authentic-Corpus Experiments:** `run_authentic_experiments.py`, `results/authentic_corpus/*`
3. **Task 3 — Expanded Claim Mapping Validation (90 Pairs):** `data/claim_mapping_validation_dataset.json`, `claim_mapper.py`, `results/claim_mapping_validation_report.json`, `results/claim_mapping_per_domain.csv`
4. **Task 4 — PatentSBERTa Model Comparison:** `run_patentsberta_comparison.py`, `results/model_comparison.csv`, `results/authentic_corpus/authentic_model_comparison.csv`
5. **Task 5 — Large Patent Collection Scale Benchmark:** `scale_benchmark.py`, `results/scale_benchmark.csv`
6. **Task 6 — Complete Automated Test Suite:** `tests/test_platform.py`, `results/test_suite_report.json`

## Quick Verification
1. Extract into your `hybrid_patent_ai_project/` folder.
2. Run all tests: `python -m unittest discover -s tests -v`
3. When online, run PatentSBERTa comparison: `python run_patentsberta_comparison.py --online`
