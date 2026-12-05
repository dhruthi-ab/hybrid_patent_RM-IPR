# Hybrid AI-Based Patent Prior-Art Retrieval — Research Validation Report

**Generated UTC:** `2026-12-02T13:13:41.183045+00:00`

---

## 1. Data & Annotation Provenance Separation

| Artifact / Corpus | Provenance Classification | Record Count | Notes |
| --- | --- | --- | --- |
| `data/patents_real_benchmark.csv` + `benchmark_queries.json` | `SYNTHETIC_DEMONSTRATION_ONLY` | 350 records / 52 queries | Programmatic family variants for pipeline ablation testing only; excluded from authentic findings. |
| `data/patents_authentic_ccdv.csv` + `human_qrels_real_benchmark.json` | `CURATED_REAL_CORPUS_PENDING_INDEPENDENT_REVIEW` | 1000 authentic abstracts / 56 curated judgments | Status breakdown: `curated_pending_independent_review`=56, `human_reviewed`=0, `adjudicated_consensus`=0; Cohen's kappa=`None` (`pending_independent_annotations`); 116 blinded pairs awaiting dual examiners. |
| `data/claim_mapping_validation_dataset.json` + `claim_mapping_external_template.json` | `INTERNAL_CURATED_VALIDATION_SET` | 120 internal curated / 0 external reviewed | `independently_human_reviewed=False`; external status=`AWAITING_EXTERNAL_HUMAN_REVIEWED_DATA`. |
| `data/patents_verified_hupd_5k.csv` | `VERIFIED_AUTHENTIC_USPTO_HUPD` (`is_synthetic=false`, `metadata_verified=true`) | 5200 rows (5198 unique publications) | `unique_records=5200`, `unique_applications=5200`, `unique_verified_families=0` (derived dedup keys `5200` are NOT verified families). |

### 1a. HUPD 5,200-Record Metadata & Missing-Field Audit (`results/hupd_5k_provenance_audit.json`)

- **Counts:** Total Rows = `5200` | Unique `patent_id` = `5200` | Unique `publication_number` = `5198` | Unique `application_number` = `5200` | Unique Verified Families = `0` | Verified Citations = `0`.
- **Unavailable / Unverified Metadata (`0.0%` coverage):** `['priority_date', 'assignee', 'family_id', 'cited_patents', 'cited_by_patents']` — never backfilled or labeled as verified.

---

## 2. Isolated Authentic-Corpus Retrieval Results (`results/authentic_corpus/`, Curated Pending Independent Review)

| Method | Split | MAP | MRR | Family MAP | Family MRR | Family Recall@10 | Unique Families@10 | P@1 | P@5 | P@10 | Recall@5 | Recall@10 | Recall@50 | nDCG@5 | nDCG@10 | Avg Latency (ms) | MAP_95CI | Delta_MAP_vs_BM25_95CI | Wilcoxon_vs_BM25 | Corpus_Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 (Okapi Lexical) | test (n=6) | 0.8386 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.3667 | 0.2333 | 0.7778 | 0.9444 | 0.9444 | 0.786 | 0.8555 | 63.5979 | 0.8386 [0.6586, 0.9683] | - | Baseline | CURATED_REAL_CORPUS_PENDING_INDEPENDENT_REVIEW |
| SBERT (Dense MiniLM) | test (n=6) | 0.837 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.4333 | 0.2167 | 0.8889 | 0.8889 | 0.9444 | 0.8564 | 0.8607 | 29.9636 | 0.8370 [0.6917, 0.9583] | -0.0016 [-0.1513, 0.1481] | 1.000e+00 (ns) [low-n] | CURATED_REAL_CORPUS_PENDING_INDEPENDENT_REVIEW |
| Hybrid Convex (a=0.1) | test (n=6) | 0.9017 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.4333 | 0.2167 | 0.8889 | 0.8889 | 0.9444 | 0.8811 | 0.8811 | 18.1596 | 0.9017 [0.7778, 1.0000] | +0.0631 [-0.0220, 0.1481] | 5.000e-01 (ns) [low-n] | CURATED_REAL_CORPUS_PENDING_INDEPENDENT_REVIEW |
| Hybrid RRF (k=60) | test (n=6) | 0.8912 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.4333 | 0.2333 | 0.8889 | 0.9444 | 0.9444 | 0.87 | 0.889 | 27.9338 | 0.8912 [0.7431, 1.0000] | +0.0526 [-0.0060, 0.1296] | 5.000e-01 (ns) [low-n] | CURATED_REAL_CORPUS_PENDING_INDEPENDENT_REVIEW |
| Cross-Encoder Fixed-20 (Cold) | test (n=6) | 0.8981 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.4667 | 0.2333 | 0.9444 | 0.9444 | 0.9444 | 0.8857 | 0.8857 | 2254.8175 | 0.8981 [0.7500, 1.0000] | +0.0595 [-0.0424, 0.1614] | 3.750e-01 (ns) [low-n] | CURATED_REAL_CORPUS_PENDING_INDEPENDENT_REVIEW |
| Cross-Encoder Adaptive (M<=12, batch=32, 256 tok) | test (n=6) | 0.8054 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.4333 | 0.2167 | 0.8889 | 0.8889 | 0.9444 | 0.8452 | 0.8452 | 1482.3112 | 0.8054 [0.6759, 0.9259] | -0.0332 [-0.1740, 0.1001] | 8.125e-01 (ns) [low-n] | CURATED_REAL_CORPUS_PENDING_INDEPENDENT_REVIEW |
| Query Refinement + Hybrid | test (n=6) | 0.8151 | 0.9167 | 1.0 | 1.0 | 1.0 | 1.0 | 0.8333 | 0.4333 | 0.2167 | 0.8889 | 0.8889 | 1.0 | 0.8197 | 0.8197 | 67.3274 | 0.8151 [0.6243, 0.9583] | -0.0235 [-0.1439, 0.0783] | 6.250e-01 (ns) [low-n] | CURATED_REAL_CORPUS_PENDING_INDEPENDENT_REVIEW |

### Authentic-Corpus Pairwise Significance & 95% Bootstrap CIs

| Comparison | Baseline | Challenger | Baseline_MAP | Challenger_MAP | Delta_MAP_95CI | Baseline_nDCG10 | Challenger_nDCG10 | Baseline_Latency_ms | Challenger_Latency_ms | Wilcoxon_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 vs Dense SBERT | BM25 (Okapi Lexical) | SBERT (Dense MiniLM) | 0.8386 | 0.837 | -0.0016 [-0.1513, 0.1481] | 0.8555 | 0.8607 | 63.6 | 29.96 | 1.000e+00 (ns) [low-n] |
| BM25 vs Hybrid Convex | BM25 (Okapi Lexical) | Hybrid Convex (a=0.1) | 0.8386 | 0.9017 | +0.0631 [-0.0220, 0.1481] | 0.8555 | 0.8811 | 63.6 | 18.16 | 5.000e-01 (ns) [low-n] |
| BM25 vs Hybrid RRF | BM25 (Okapi Lexical) | Hybrid RRF (k=60) | 0.8386 | 0.8912 | +0.0526 [-0.0060, 0.1296] | 0.8555 | 0.889 | 63.6 | 27.93 | 5.000e-01 (ns) [low-n] |
| Hybrid Convex vs Query Refinement | Hybrid Convex (a=0.1) | Query Refinement + Hybrid | 0.9017 | 0.8151 | -0.0866 [-0.2086, -0.0030] | 0.8811 | 0.8197 | 18.16 | 67.33 | 2.500e-01 (ns) [low-n] |
| Cross-Encoder Fixed-20 vs Adaptive | Cross-Encoder Fixed-20 (Cold) | Cross-Encoder Adaptive (M<=12, batch=32, 256 tok) | 0.8981 | 0.8054 | -0.0927 [-0.2000, 0.0000] | 0.8857 | 0.8452 | 2254.82 | 1482.31 | 5.000e-01 (ns) [low-n] |

> **Statistical Interpretation Note:** On the small held-out authentic test split (`n=6` queries), all pairwise Wilcoxon tests yield `p >= 0.25 (ns) [low-n]` and 95% paired bootstrap confidence intervals for `Delta_MAP` span `0`. Accordingly, **no statistical superiority is claimed** for hybrid or cross-encoder variants over BM25 or Dense SBERT on this sample.

---

## 3. PatentSBERTa vs General SBERT vs Fine-Tuned Patent SBERT (Authentic Corpus)

| Model | Model_Path | Model_Version | Max_Seq_Length | Status | Corpus_Type | Embedding_Dim | Evaluation_Mode | MAP | MAP_95CI | MRR | P@10 | Recall@10 | nDCG@10 | Avg_Latency_ms | Delta_MAP_vs_General_95CI | Wilcoxon_vs_General |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| General SBERT (all-MiniLM-L6-v2) | sentence-transformers/all-MiniLM-L6-v2 | huggingface_cached_snapshot | 256 | evaluated | AUTHENTIC_CORPUS | 384 | Dense Semantic Only | 0.837 | 0.8370 [0.6917, 0.9583] | 1.0 | 0.2167 | 0.8889 | 0.8607 | 25.08 | - | Baseline |
| General SBERT (all-MiniLM-L6-v2) | sentence-transformers/all-MiniLM-L6-v2 | huggingface_cached_snapshot | 256 | evaluated | AUTHENTIC_CORPUS | 384 | Hybrid Convex (val-tuned a=0.1) | 0.9017 | 0.9017 [0.7778, 1.0000] | 1.0 | 0.2167 | 0.8889 | 0.8811 | 28.87 | - | Baseline |
| General SBERT (all-MiniLM-L6-v2) | sentence-transformers/all-MiniLM-L6-v2 | huggingface_cached_snapshot | 256 | evaluated | AUTHENTIC_CORPUS | 384 | Hybrid RRF (k=60) | 0.8912 | 0.8912 [0.7431, 1.0000] | 1.0 | 0.2333 | 0.9444 | 0.889 | 24.43 | - | Baseline |
| Fine-Tuned Patent SBERT (Local) | models/patent_hybrid_finetuned | local_finetuned | 256 | evaluated | AUTHENTIC_CORPUS | 384 | Dense Semantic Only | 0.8366 | 0.8366 [0.6905, 0.9583] | 1.0 | 0.2167 | 0.8889 | 0.8608 | 26.82 | -0.0004 [-0.0012, 0.0000] | 1.000e+00 (ns) [low-n] |
| Fine-Tuned Patent SBERT (Local) | models/patent_hybrid_finetuned | local_finetuned | 256 | evaluated | AUTHENTIC_CORPUS | 384 | Hybrid Convex (val-tuned a=0.1) | 0.9008 | 0.9008 [0.7778, 1.0000] | 1.0 | 0.2167 | 0.8889 | 0.8811 | 14.5 | -0.0009 [-0.0027, 0.0000] | 1.000e+00 (ns) [low-n] |
| Fine-Tuned Patent SBERT (Local) | models/patent_hybrid_finetuned | local_finetuned | 256 | evaluated | AUTHENTIC_CORPUS | 384 | Hybrid RRF (k=60) | 0.8912 | 0.8912 [0.7431, 1.0000] | 1.0 | 0.2333 | 0.9444 | 0.8884 | 12.29 | +0.0000 [0.0000, 0.0000] | 1.000 (identical) |
| PatentSBERTa (AI-Growth-Lab) | AI-Growth-Lab/PatentSBERTa | 3ff1d553c861 | 512 | evaluated | AUTHENTIC_CORPUS | 768 | Dense Semantic Only | 0.7645 | 0.7645 [0.5936, 0.9259] | 1.0 | 0.2167 | 0.8889 | 0.806 | 89.27 | -0.0726 [-0.1133, -0.0318] | 1.250e-01 (ns) [low-n] |
| PatentSBERTa (AI-Growth-Lab) | AI-Growth-Lab/PatentSBERTa | 3ff1d553c861 | 512 | evaluated | AUTHENTIC_CORPUS | 768 | Hybrid Convex (val-tuned a=0.0) | 0.7645 | 0.7645 [0.5936, 0.9259] | 1.0 | 0.2167 | 0.8889 | 0.806 | 14.3 | -0.1372 [-0.2526, -0.0407] | 1.250e-01 (ns) [low-n] |
| PatentSBERTa (AI-Growth-Lab) | AI-Growth-Lab/PatentSBERTa | 3ff1d553c861 | 512 | evaluated | AUTHENTIC_CORPUS | 768 | Hybrid RRF (k=60) | 0.8519 | 0.8519 [0.6944, 0.9722] | 1.0 | 0.2333 | 0.9444 | 0.8458 | 13.87 | -0.0394 [-0.0949, -0.0023] | 2.500e-01 (ns) [low-n] |

> **Model Comparison Caveat:** All pairwise model differences on `test n=6` yield `Wilcoxon p >= 0.125 (ns) [low-n]` with `Delta_MAP` 95% CIs crossing zero. Under the current sample size and without independent human qrels, superiority between embedding architectures cannot be statistically asserted.

### Synthetic Split Model Comparison (`SYNTHETIC_DEMONSTRATION_ONLY` — Kept Strictly Separate)

| Model | Model_Path | Model_Version | Max_Seq_Length | Status | Corpus_Type | Embedding_Dim | Evaluation_Mode | MAP | MAP_95CI | MRR | P@10 | Recall@10 | nDCG@10 | Avg_Latency_ms | Delta_MAP_vs_General_95CI | Wilcoxon_vs_General |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| General SBERT (all-MiniLM-L6-v2) | sentence-transformers/all-MiniLM-L6-v2 | huggingface_cached_snapshot | 256 | evaluated | SYNTHETIC_DEMONSTRATION_ONLY | 384 | Dense Semantic Only | 0.6813 | 0.6813 [0.6539, 0.7095] | 0.9624 | 0.5645 | 0.8065 | 0.7538 | 37.13 | - | Baseline |
| General SBERT (all-MiniLM-L6-v2) | sentence-transformers/all-MiniLM-L6-v2 | huggingface_cached_snapshot | 256 | evaluated | SYNTHETIC_DEMONSTRATION_ONLY | 384 | Hybrid Convex (val-tuned a=0.3) | 0.6865 | 0.6865 [0.6593, 0.7125] | 0.9785 | 0.5645 | 0.8065 | 0.7592 | 17.93 | - | Baseline |
| General SBERT (all-MiniLM-L6-v2) | sentence-transformers/all-MiniLM-L6-v2 | huggingface_cached_snapshot | 256 | evaluated | SYNTHETIC_DEMONSTRATION_ONLY | 384 | Hybrid RRF (k=60) | 0.8943 | 0.8943 [0.8765, 0.9095] | 1.0 | 0.6806 | 0.9724 | 0.9495 | 24.27 | - | Baseline |
| Fine-Tuned Patent SBERT (Local) | models/patent_hybrid_finetuned | local_finetuned | 256 | evaluated | SYNTHETIC_DEMONSTRATION_ONLY | 384 | Dense Semantic Only | 0.6858 | 0.6858 [0.6580, 0.7138] | 0.9785 | 0.5645 | 0.8065 | 0.7582 | 33.22 | +0.0045 [-0.0004, 0.0119] | 1.326e-01 (ns) |
| Fine-Tuned Patent SBERT (Local) | models/patent_hybrid_finetuned | local_finetuned | 256 | evaluated | SYNTHETIC_DEMONSTRATION_ONLY | 384 | Hybrid Convex (val-tuned a=0.5) | 0.6852 | 0.6852 [0.6582, 0.7107] | 0.9624 | 0.5613 | 0.8018 | 0.7542 | 19.27 | -0.0013 [-0.0097, 0.0059] | 9.096e-01 (ns) |
| Fine-Tuned Patent SBERT (Local) | models/patent_hybrid_finetuned | local_finetuned | 256 | evaluated | SYNTHETIC_DEMONSTRATION_ONLY | 384 | Hybrid RRF (k=60) | 0.8965 | 0.8965 [0.8775, 0.9119] | 1.0 | 0.6839 | 0.977 | 0.9526 | 19.14 | +0.0023 [-0.0006, 0.0053] | 2.135e-01 (ns) [low-n] |
| PatentSBERTa (AI-Growth-Lab) | AI-Growth-Lab/PatentSBERTa | 3ff1d553c861 | 512 | evaluated | SYNTHETIC_DEMONSTRATION_ONLY | 768 | Dense Semantic Only | 0.675 | 0.6750 [0.6420, 0.7105] | 0.9597 | 0.5452 | 0.7788 | 0.737 | 139.06 | -0.0063 [-0.0445, 0.0337] | 8.451e-01 (ns) |
| PatentSBERTa (AI-Growth-Lab) | AI-Growth-Lab/PatentSBERTa | 3ff1d553c861 | 512 | evaluated | SYNTHETIC_DEMONSTRATION_ONLY | 768 | Hybrid Convex (val-tuned a=0.8) | 0.6783 | 0.6783 [0.6400, 0.7173] | 0.9543 | 0.5452 | 0.7788 | 0.7392 | 20.22 | -0.0082 [-0.0513, 0.0357] | 8.936e-01 (ns) |
| PatentSBERTa (AI-Growth-Lab) | AI-Growth-Lab/PatentSBERTa | 3ff1d553c861 | 512 | evaluated | SYNTHETIC_DEMONSTRATION_ONLY | 768 | Hybrid RRF (k=60) | 0.8891 | 0.8891 [0.8615, 0.9159] | 0.9839 | 0.6839 | 0.977 | 0.9459 | 19.1 | -0.0051 [-0.0327, 0.0250] | 7.704e-01 (ns) |

---

## 4. Claim Mapping Validation (`INTERNAL_CURATED_VALIDATION_SET`, `120` Pairs)

- **Provenance:** `evidence_origin=INTERNAL_CURATED_VALIDATION_SET`, `independently_human_reviewed=False`, `review_status=curated_pending_independent_review`.
- **External Independent Validation:** `status=AWAITING_EXTERNAL_HUMAN_REVIEWED_DATA`, `external_examples_count=0`, `internal_overlap_count=0`.
- **Leak-Free Group Split Audit:** `{'n_train': 72, 'n_test': 48, 'train_unique_elements': 24, 'test_unique_elements': 16, 'shared_element_leakage': 0}`
- **Selected Train-Optimal Thresholds:** `{'name': 'Balanced Partial-Recall (0.64/0.35, 0.26/0.12)', 'exact_sem': 0.64, 'exact_kw': 0.35, 'partial_sem': 0.26, 'partial_kw': 0.12}`
- **Full 120-Pair Evaluation:** Accuracy = `0.925`, Macro-F1 = `0.9249`, Partial Recall = `0.875`, Group-KFold OOF Calibrator Acc = `0.9583`, Brier = `0.0719`

| Strategy | Train_Acc | Train_Macro_F1 | Train_Partial_Recall | Test_Acc | Test_Macro_F1 | Test_Partial_Precision | Test_Partial_Recall | Test_Partial_F1 | Test_Exact_F1 | Test_Missing_F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Legacy Heuristic (0.66/0.38, 0.42/0.22) | 0.7222 | 0.7012 | 0.3333 | 0.7917 | 0.7691 | 1.0 | 0.375 | 0.5455 | 1.0 | 0.7619 |
| Moderate Partial (0.65/0.36, 0.32/0.15) | 0.8194 | 0.8163 | 0.625 | 0.9375 | 0.9369 | 1.0 | 0.8125 | 0.8966 | 1.0 | 0.9143 |
| Balanced Partial-Recall (0.64/0.35, 0.26/0.12) | 0.9028 | 0.9025 | 0.875 | 0.9583 | 0.9582 | 1.0 | 0.875 | 0.9333 | 1.0 | 0.9412 |
| High Partial-Recall (0.62/0.32, 0.22/0.10) | 0.8889 | 0.891 | 0.9167 | 0.9792 | 0.9791 | 1.0 | 0.9375 | 0.9677 | 1.0 | 0.9697 |
| Leak-Free Calibrated Logistic Model | nan | nan | nan | 0.9792 | 0.9791 | 1.0 | 0.9375 | 0.9677 | 1.0 | 0.9697 |

---

## 5. Large-Scale Evaluation on Genuinely Unique Verified HUPD Patents (`1,000`, `2,500`, `5,000`)

| Collection_Size | Collection_Origin | Unique_Patent_IDs | Indexed_Fields | Index_Build_ms | Embedding_Memory_MB | Retrieval_Mode | Mean_Latency_ms | P50_Latency_ms | P95_Latency_ms | Throughput_QPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1000 | unique_authentic_records_1000 | 1000 | whole_document | 82469.6 | 1.46 | BM25 (Lexical) | 64.47 | 61.65 | 79.6 | 15.51 |
| 1000 | unique_authentic_records_1000 | 1000 | whole_document | 82469.6 | 1.46 | Dense SBERT | 40.39 | 38.0 | 58.91 | 24.76 |
| 1000 | unique_authentic_records_1000 | 1000 | whole_document | 82469.6 | 1.46 | Hybrid Convex | 41.79 | 42.9 | 50.13 | 23.93 |
| 1000 | unique_authentic_records_1000 | 1000 | whole_document | 82469.6 | 1.46 | Hybrid RRF | 37.37 | 35.94 | 47.48 | 26.76 |
| 1000 | unique_authentic_records_1000 | 1000 | whole_document | 82469.6 | 1.46 | Cross-Encoder (Adaptive M<=12, batch=32) | 1101.33 | 1123.04 | 1341.81 | 0.91 |
| 2500 | unique_authentic_records_2500 | 2500 | whole_document | 227728.9 | 3.66 | BM25 (Lexical) | 88.77 | 69.49 | 168.56 | 11.27 |
| 2500 | unique_authentic_records_2500 | 2500 | whole_document | 227728.9 | 3.66 | Dense SBERT | 49.68 | 48.19 | 58.82 | 20.13 |
| 2500 | unique_authentic_records_2500 | 2500 | whole_document | 227728.9 | 3.66 | Hybrid Convex | 60.11 | 56.79 | 88.16 | 16.64 |
| 2500 | unique_authentic_records_2500 | 2500 | whole_document | 227728.9 | 3.66 | Hybrid RRF | 71.6 | 68.45 | 106.67 | 13.97 |
| 2500 | unique_authentic_records_2500 | 2500 | whole_document | 227728.9 | 3.66 | Cross-Encoder (Adaptive M<=12, batch=32) | 1210.14 | 1275.73 | 1487.57 | 0.83 |
| 5000 | unique_authentic_records_5000 | 5000 | whole_document | 470035.8 | 7.32 | BM25 (Lexical) | 222.0 | 133.99 | 585.57 | 4.5 |
| 5000 | unique_authentic_records_5000 | 5000 | whole_document | 470035.8 | 7.32 | Dense SBERT | 85.91 | 79.02 | 110.21 | 11.64 |
| 5000 | unique_authentic_records_5000 | 5000 | whole_document | 470035.8 | 7.32 | Hybrid Convex | 78.82 | 76.32 | 99.53 | 12.69 |
| 5000 | unique_authentic_records_5000 | 5000 | whole_document | 470035.8 | 7.32 | Hybrid RRF | 77.81 | 74.2 | 96.11 | 12.85 |
| 5000 | unique_authentic_records_5000 | 5000 | whole_document | 470035.8 | 7.32 | Cross-Encoder (Adaptive M<=12, batch=32) | 1121.3 | 1026.8 | 1482.69 | 0.89 |

---

## 6. Cross-Encoder Latency Optimization (`results/rerank_latency_benchmark.csv`, Synthetic Benchmark Split)

| Configuration | Queries | Strategy | Max_Candidates | Batch_Size | Max_Tokens | Cache_Enabled | MAP | MAP_95CI | MRR | nDCG@10 | Avg_Latency_ms | Speedup_vs_Baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Stage-1 Hybrid Only (No Re-Rank) | 31 | fixed_top_k | 0 | 32 | 512 | False | 0.6865 | 0.6865 [0.6593, 0.7125] | 0.9785 | 0.7592 | 67.98 | 1.00x |
| Baseline Fixed-20 (512 tok, Cold) | 31 | fixed_top_k | 20 | 1 | 512 | False | 0.6561 | 0.6561 [0.6389, 0.6743] | 1.0 | 0.7391 | 1851.59 | 1.00x |
| Batched Fixed-20 (batch=32, 256 tok, Cold) | 31 | fixed_top_k | 20 | 32 | 256 | False | 0.6549 | 0.6549 [0.6385, 0.6724] | 1.0 | 0.74 | 1477.48 | 1.25x |
| Adaptive Margin (M<=12, batch=32, 256 tok, Cold) | 31 | adaptive_margin | 12 | 32 | 256 | False | 0.6626 | 0.6626 [0.6373, 0.6917] | 0.9462 | 0.7283 | 841.77 | 2.20x |
| Adaptive Margin + Cache (Warm Repeat) | 31 | adaptive_margin | 12 | 32 | 256 | True | 0.6626 | 0.6626 [0.6373, 0.6917] | 0.9462 | 0.7283 | 19.08 | 97.03x |

---

## 7. Automated Test Suite Status (`results/test_suite_report.json`)

- **Tests Run:** `29` | **Failures:** `0` | **Errors:** `0` | **Success:** `True` | **Duration:** `18.342 s`

---

## 8. Remaining External Dependencies & Honest Limitations
- **Independent Human Examiners (Retrieval Qrels):** `data/annotation_blind_pack_reviewer_1.csv` and `data/annotation_blind_pack_reviewer_2.csv` contain 116 identical blinded query-patent pairs (`0` completed so far). Both reviewers must independently score all pairs before running `import_reviewer_csv()` and `adjudicate_dual_reviewers()` to compute Cohen's kappa and reach `VERIFIED_INDEPENDENT_DUAL_HUMAN_REVIEWED`.
- **Independent Claim-Mapping Review:** The 120-pair claim-mapping benchmark is an internally curated validation set (`INTERNAL_CURATED_VALIDATION_SET`). Independent patent-examiner claim annotations should be populated into `data/claim_mapping_external_template.json` and evaluated with `evaluate_external_claim_validation()`.
- **HUPD Metadata Gaps & Low Statistical Power:** `data/patents_verified_hupd_5k.csv` lacks assignee, priority_date, family_id, and citation graph fields (0.0% in source sample), and the authentic CCDV test split (`n=6`) lacks statistical power (`p >= 0.125`) to prove superiority across models.