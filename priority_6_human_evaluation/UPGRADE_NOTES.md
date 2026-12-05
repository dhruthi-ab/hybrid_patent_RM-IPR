# Hybrid Patent RM-IPR — 6-Priority Upgrade Pack

Extract any individual priority zip OR `hybrid_patent_RM-IPR_6_priority_upgrades_complete.zip`
directly into the root of your `hybrid_patent_RM-IPR` repository (overwriting existing files).

## Included Upgrades
1. **Priority 1 – Benchmark Reliability (`priority_1_benchmark_reliability.zip`)**
   - Documented TREC `fixed_k` vs `returned_k` Precision@K convention (`compute_precision_at_k`)
   - Graded `0-3` nDCG@K (`compute_ndcg_at_k`, `data/benchmark_queries.json`, `data/qrels.txt`)
   - Vocabulary mismatch (`VMRR@10`) using the retrieval tokenizer `patent_tokenize` (not whitespace `.split()`)
   - Consistent non-parametric statistical protocol (`compute_paired_significance`: exact Wilcoxon + sign-flip permutation, no parametric t-test fallback)
   - Holm-Bonferroni & Benjamini-Hochberg multiple-comparison corrections (`apply_multiple_comparison_correction`)
   - 95% bootstrap confidence intervals across all summaries

2. **Priority 2 – Claim Evidence Accuracy (`priority_2_claim_evidence_accuracy.zip`)**
   - Independent vs dependent claim limitation segmentation (`parse_claim_limitations`, `extract_invention_elements`)
   - Exact verbatim supporting passages with `claim_id`, `paragraph_id`, character offsets, and `citation_ref`
   - Explicit separation of Direct Textual Evidence vs Semantic Similarity Only (`compute_direct_textual_evidence`)
   - Persistent human reviewer match corrections (`save_claim_match_correction`, `apply_human_corrections_to_mappings`)
   - Explicit legal disclaimer: similarity alone cannot establish anticipation, obviousness, or patentability

3. **Priority 3 – Dataset Quality (`priority_3_dataset_quality.zip`)**
   - Strict separation between real patent corpora (`patents_verified_hupd_5k.csv`, `patents_authentic_ccdv.csv`) and synthetic demo corpora (`patents_real_benchmark.csv`, `patents_demo.csv`)
   - Guard blocking mixed synthetic + real records (`enforce_real_only_corpus`)
   - Verification of publication identifiers, source URLs, publication/priority dates, source/retrieval timestamps, missing/duplicate checks, and documented relevance label origins (`audit_dataset_quality`)

4. **Priority 4 – Temporal Evaluation (`priority_4_temporal_evaluation.zip`)**
   - Per-query cutoff date evaluation (`evaluate_temporal_prior_art` restricting candidates to `publication_date <= cutoff_date`)
   - Zero future-publication leakage audit vs unfiltered baseline (`results/temporal_evaluation.csv`, `results/temporal_evaluation_audit.json`)

5. **Priority 5 – Scalability (`priority_5_scalability_100k.zip`)**
   - `ScalableVectorIndex` supporting `exact_numpy`, pure NumPy/sklearn `ivf_flat`, and optional `faiss_ivf`
   - Scale benchmark across `1,000 -> 10,000 -> 50,000 -> 100,000` records measuring indexing time, query latency (mean/p50/p95/QPS), RSS/index memory, and retrieval quality (`Recall@10`, `MRR`, `nDCG@10`) in `results/scale_benchmark_100k.csv`

6. **Priority 6 – Human Evaluation (`priority_6_human_evaluation.zip`)**
   - Dedicated Expert Review & Export Studio (`app.py` Tab 6 + `annotation_workflow.py`)
   - Rate retrieved patents (0-3), mark Relevant/Irrelevant, grade & correct claim-element matches, and export annotated JSON/CSV evaluation bundles (`export_annotated_evaluation_data`)
