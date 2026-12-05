# ⚖️ Hybrid AI-Based Patent Prior-Art Retrieval & Intelligence Platform

A multi-stage patent prior-art retrieval, evidence-mapping, and evaluation platform combining:
- **Lexical Retrieval:** Okapi BM25 with patent domain tokenization & boilerplate legal stopword filtering
- **Dense Semantic Retrieval:** Sentence Transformers (`all-MiniLM-L6-v2`, `PatentSBERTa`, and locally fine-tuned models)
- **Section-Aware Multi-Field Scoring:** Configurable weighting across Title, Abstract, Description, and Claims
- **Advanced Fusion:** Calibrated Convex Combination & Weighted Reciprocal Rank Fusion (RRF)
- **Two-Stage Neural Re-Ranking:** `cross-encoder/ms-marco-MiniLM-L-6-v2` with tokenizer-aware token-budget truncation
- **Strict Classification, Temporal & Family Controls:** Hierarchical CPC/IPC filtering (Section/Class/Subclass/Group/Subgroup), legal/temporal prior-art date cutoff filtering (`priority_or_filing`, `publication`, `earliest_verified`), and post-rerank `family_id` deduplication
- **Citation Network & Human Feedback:** Backward/forward citation & co-citation inspection across retrieved patents, plus persistent human relevance feedback logging (`data/human_relevance_feedback.jsonl`)
- **Preliminary Prior-Art Collision-Risk Indicator:** Uncalibrated algorithmic similarity & keyword differential breakdown (**strictly non-legal**; not a determination of patentability under 35 U.S.C. §§ 102/103 or EPC Art. 54/56)
- **Provenance-Audited Evaluation & Fine-Tuning:** Document-level and patent family-level retrieval metrics (`MAP`, `Family MAP`, `Family Recall@10`, graded `nDCG@10`, `VMRR@10` via `patent_tokenize`, documented TREC `fixed_k` `Precision@K`), family-disjoint `val`/`test` splits, non-parametric Wilcoxon + exact permutation testing with Holm-Bonferroni/BH correction, temporal `publication_date <= cutoff_date` prior-art evaluation, and `ScalableVectorIndex` (IVF-Flat / optional FAISS) scaling up to 100,000 records
- **Expert Review & Claim-Evidence Workflow:** Independent claim limitation extraction, verbatim passage citations with claim/paragraph IDs, direct textual vs. semantic-only evidence separation, and an interactive Expert Review & Export Studio for rating patents, grading/correcting claim matches, and exporting JSON/CSV evaluation bundles

---

## 🔎 Data Provenance, Annotations & Honest Limitations

> **Strict Provenance Separation Notice:**
> - **Synthetic Demonstration Split (`SYNTHETIC_DEMONSTRATION_ONLY`):** `data/patents_real_benchmark.csv` (350 records), `data/benchmark_queries.json` (52 queries), `data/qrels.txt`, and `data/patent_training_pairs.json` are synthetic demonstration artifacts for ablation and regression testing only.
> - **Authentic CCDV Benchmark (`CURATED_REAL_CORPUS_PENDING_INDEPENDENT_REVIEW`):** `data/patents_authentic_ccdv.csv` (1,000 real patent abstracts) and `data/human_qrels_real_benchmark.json` contain 56 curated judgments under `review_status="curated_pending_independent_review"` (`human_reviewed_count=0`, `cohens_kappa=None`). Independent dual-reviewer sign-off is pending on 116 identical blinded query-patent pairs in `data/annotation_blind_pack_reviewer_1.csv` and `data/annotation_blind_pack_reviewer_2.csv`.
> - **Verified USPTO HUPD Corpus (`VERIFIED_AUTHENTIC_USPTO_HUPD`):** `data/patents_verified_hupd_5k.csv` contains **5,200** unique HUPD application records (`5,200` unique `patent_id`, `5,198` non-empty unique `publication_number`, `5,200` unique `application_number`). Verified fields: 100% title, abstract, description, claims, CPC/IPC, filing & publication dates; 99.96% `publication_number` & `source_url`.
> - **Unavailable / Unverified Metadata (`0.0%` in HUPD):** `priority_date`, `assignee`, `family_id`, `cited_patents`, and `cited_by_patents` are absent (`0.0%`) in the source HUPD sample and are **never backfilled or marked as verified** (`unique_verified_families = 0`; internal `_dedup_family_key` values are conservative deduplication keys, not patent families).
> - **Claim-Mapping Validation (`INTERNAL_CURATED_VALIDATION_SET`):** `data/claim_mapping_validation_dataset.json` (120 element-disjoint pairs) is internally curated (`independently_human_reviewed=false`) and strictly separated from `data/claim_mapping_external_template.json` (`status="AWAITING_EXTERNAL_HUMAN_REVIEWED_DATA"`).
> - **Statistical Power Limitation:** On the authentic CCDV test split (`test n=6`), paired Wilcoxon tests yield `p >= 0.25 (ns)` for retrieval methods and `p >= 0.125 (ns)` for embedding model comparisons (`General SBERT` vs `Fine-Tuned Patent SBERT` vs `PatentSBERTa`), with 95% bootstrap confidence intervals crossing zero. **No superiority is claimed** where statistical significance is unsupported.

---

## 🚀 Key Engineering & Methodology Safeguards

1. **No Fabricated Patent Metadata (`download_uspto.py`, `search_engine.py`)**
   - Missing optional fields (`claims`, `cpc_class`, `ipc_section`, `assignee`, `filing_date`, `source_url`) remain empty (`""`) instead of being filled with placeholder defaults like `G06F` or synthetic patent IDs.
2. **Strict IPC/CPC Filtering (`search_engine.py`, `app.py`)**
   - Supports filtering by IPC section and CPC class prefixes (e.g. `G06N, H01M`). If zero records match the active filter, `search()` returns an empty result set (`filter_matched=False`) rather than falling back to unfiltered results.
3. **Tokenizer-Aware Cross-Encoder Truncation (`search_engine.py`)**
   - Candidate query-document pairs are truncated using the Cross-Encoder's own tokenizer within its `max_length` token budget rather than arbitrary character slicing.
4. **Post-Reranking Patent Family Deduplication (`search_engine.py`, `app.py`)**
   - Collapses duplicate family/continuation members sharing `family_id` after scoring and re-ranking, surfacing `family_size` and `collapsed_family_members` in the UI.
5. **Family-Disjoint Evaluation & Leak-Free Training (`create_benchmark_data.py`, `evaluator.py`, `trainer.py`)**
   - `val` (21 queries across 10 base families) is reserved for tuning $\alpha$; `test` (31 queries across 15 completely disjoint base families) is reserved for final reporting.
   - `trainer.py` audits training triplets against `benchmark_queries.json`, removes any overlap with held-out `test` families/queries, drops duplicate/degenerate pairs, and splits `train`/`val` at the family-group level.

---

## 🛠️ Installation & Setup

### 1. Create / Use Virtual Environment & Install Pinned Dependencies
```powershell
cd C:\Users\hp\Desktop\mini_projects\hybrid_patent_ai_project
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Run Automated Verification Tests
```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

### 3. Run Isolated Authentic-Corpus Experiments & Provenance Audits
```powershell
.\venv\Scripts\python.exe run_authentic_experiments.py --csv data/patents_authentic_ccdv.csv --queries data/real_benchmark_queries.json --qrels data/human_qrels_real_benchmark.json
```

### 4. Compare General SBERT, Fine-Tuned Patent SBERT & PatentSBERTa
```powershell
.\venv\Scripts\python.exe run_patentsberta_comparison.py
```

### 5. Run Unique HUPD & 100K Scalability Benchmarks
```powershell
.\venv\Scripts\python.exe scale_benchmark.py --csv data/patents_verified_hupd_5k.csv
.\venv\Scripts\python.exe scale_benchmark.py --stress-100k
```

### 6. Run Temporal Prior-Art Cutoff Evaluation & Synthetic Ablation Suite
```powershell
.\venv\Scripts\python.exe -c "from evaluator import evaluate_temporal_prior_art; print(evaluate_temporal_prior_art()['summary_df'].to_string())"
.\venv\Scripts\python.exe run_experiment.py --config configs/experiment_default.json
.\venv\Scripts\python.exe generate_research_report.py
```

### 7. Launch the Streamlit Dashboard
```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

---

## 🧪 Project Structure

```text
hybrid_patent_ai_project/
├── app.py                          # Streamlit dashboard (CPC/IPC filters, family/provenance metrics, human review & studio)
├── search_engine.py                # BM25 + SBERT + section scoring + batched/adaptive Cross-Encoder + family dedup
├── real_benchmark.py               # Authentic CCDV/USPTO corpus builder, graded 0-3 qrels & strict kappa validation
├── annotation_workflow.py          # Identical blind-pack export (overwrite-safe), grade/ID validation & adjudication
├── reproducibility.py              # Seeding, SHA-256 dataset versioning, config loader & 95% bootstrap CIs
├── run_experiment.py               # Reproducible CLI runner emitting versioned run_manifest_*.json
├── run_authentic_experiments.py    # Isolated authentic-corpus evaluation & provenance exporter
├── run_patentsberta_comparison.py  # General SBERT vs Fine-Tuned Patent SBERT vs PatentSBERTa comparison
├── scale_benchmark.py              # Unique-record indexing/latency/QPS benchmark (1k / 2.5k / 5k)
├── generate_research_report.py     # Builds results/FINAL_VALIDATION_REPORT.md, SVG figures & Plotly HTML charts
├── download_uspto.py               # Provenance-preserving USPTO/HUPD/CCDV downloader & dataset auditor
├── create_benchmark_data.py        # Synthetic demo corpus generator with provenance manifest & disjoint splits
├── evaluator.py                    # Validation alpha sweep, unseen test, real benchmark, model comparison & latency bench
├── trainer.py                      # Leak-guarded PyTorch MNRL fine-tuning with data-quality audit
├── claim_mapper.py                 # Element-to-passage claim evidence mapping, calibration & internal/external validation
├── query_analyzer.py               # Query specificity diagnostics & terminology expansion
├── report_generator.py             # Markdown / HTML / JSON prior-art report exporter
├── configs/
│   ├── experiment_default.json
│   └── experiment_authentic_corpus.json
├── requirements.txt                # Pinned Python dependencies tested in venv
├── tests/
│   └── test_platform.py            # 29-test automated suite covering retrieval, provenance, annotation & claim guards
├── results/
│   ├── FINAL_VALIDATION_REPORT.md  # Grounded validation report (metrics, CIs, caveats & test status)
│   ├── hupd_5k_provenance_audit.json
│   ├── test_suite_report.json
│   └── authentic_corpus/           # Isolated authentic CCDV benchmark outputs
└── data/
    ├── annotation_blind_pack_reviewer_1.csv
    ├── annotation_blind_pack_reviewer_2.csv
    ├── patents_verified_hupd_5k.csv
    ├── patents_authentic_ccdv.csv
    ├── real_benchmark_queries.json
    ├── human_qrels_real_benchmark.json
    ├── claim_mapping_validation_dataset.json
    ├── claim_mapping_external_template.json
    ├── benchmark_provenance.json
    ├── patents_real_benchmark.csv
    ├── benchmark_queries.json
    ├── qrels.txt
    ├── patent_training_pairs.json
    └── patents_demo.csv
```
