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
- **Provenance-Audited Evaluation & Fine-Tuning:** Document-level and patent family-level retrieval metrics (`MAP`, `Family MAP`, `Family Recall@10`), family-disjoint `val`/`test` evaluation splits, leakage-guarded PyTorch MNRL training, and explicit separation of synthetic demonstration benchmarks from verified USPTO records

---

## 🔎 Data Provenance & Evaluation Honesty

> **Important Scope Notice:**
> - **`data/patents_real_benchmark.csv`, `data/benchmark_queries.json`, `data/qrels.txt`, and `data/patent_training_pairs.json` are synthetic demonstration artifacts** (25 authored seed records + 325 programmatic variants, with programmatic family-level relevance labels). They are designed to test pipeline mechanics, fusion trade-offs, and ablation behavior, and **must not be reported as verified real-world USPTO retrieval evidence or independent human relevance judgments**.
> - **`download_uspto.py`** enforces strict provenance when ingesting external USPTO data:
>   1. **PatentsView PatentSearch API v1** (`source="patentsview"`, requires `PATENTSVIEW_API_KEY`): verified granted patent IDs, titles, abstracts, CPC codes, assignees, inventors, and filing dates.
>   2. **Harvard USPTO Patent Dataset (`HUPD/hupd`)** (`source="hupd"`): verified USPTO patent application metadata, CPC/IPCR codes, claims, and descriptions.
>   3. **Hugging Face `ccdv/patent-classification`** (`source="ccdv"`): real patent abstracts and IPC section labels only — leaves `claims`, `cpc_class`, `filing_date`, `assignee`, and `inventor` empty and uses internal `CCDV-VAL-*` record IDs rather than fabricating USPTO patent numbers or URLs.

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

### 3. Run Reproducible Research Experiment Suite
```powershell
.\venv\Scripts\python.exe run_experiment.py --config configs/experiment_default.json
```

### 4. Launch the Streamlit Dashboard
```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

---

## 🧪 Project Structure

```text
hybrid_patent_ai_project/
├── app.py                      # Streamlit dashboard (CPC/IPC filters, family dedup, human review & research studio)
├── search_engine.py            # BM25 + SBERT + section scoring + batched/adaptive Cross-Encoder + family dedup
├── real_benchmark.py           # Authentic CCDV/USPTO corpus builder, graded 0-3 human qrels & Cohen's kappa
├── reproducibility.py          # Seeding, SHA-256 dataset versioning, config loader & 95% bootstrap CIs
├── run_experiment.py           # Reproducible CLI runner emitting versioned run_manifest_*.json
├── download_uspto.py           # Provenance-preserving USPTO downloader (PatentsView v1 / HUPD / ccdv)
├── create_benchmark_data.py    # Synthetic demo corpus generator with provenance manifest & disjoint splits
├── evaluator.py                # Validation alpha sweep, unseen test, real benchmark, model comparison & latency bench
├── trainer.py                  # Leak-guarded PyTorch MNRL fine-tuning with data-quality audit
├── claim_mapper.py             # Element-to-passage claim evidence mapping, calibration & validation pipeline
├── query_analyzer.py           # Query specificity diagnostics & terminology expansion
├── report_generator.py         # Markdown / HTML / JSON prior-art report exporter
├── configs/
│   ├── experiment_default.json
│   └── experiment_authentic_corpus.json
├── requirements.txt            # Pinned Python dependencies tested in venv
├── tests/
│   └── test_platform.py        # Unit & integration tests across all priorities
└── data/
    ├── patents_authentic_ccdv.csv
    ├── real_benchmark_queries.json
    ├── human_qrels_real_benchmark.json
    ├── claim_mapping_validation_dataset.json
    ├── benchmark_provenance.json
    ├── patents_real_benchmark.csv
    ├── benchmark_queries.json
    ├── qrels.txt
    ├── patent_training_pairs.json
    └── patents_demo.csv
```
