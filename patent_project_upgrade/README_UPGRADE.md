# Backward-compatible research-integrity upgrade

This pack provides safer replacements and templates. It does not edit your GitHub
repository or overwrite existing data files.

## Files

- `trainer.py`: leakage-aware triplet training; refuses legacy records unless the
  user explicitly opts in; fixes positive/negative ID handling; records genuine
  step losses and never fabricates a fallback curve.
- `evaluator.py`: evaluates only a declared split; defaults to expert-verified
  relevance labels; fixes tokenization used for VMRR; alpha sweep is validation-only;
  does not substitute a t-test when Wilcoxon is underpowered.
- `download_uspto.py`: downloads the existing abstract-classification source but
  no longer fabricates patent numbers, claims, titles, dates, inventors, or assignees.
- `create_benchmark_data.py`: creates annotation templates only; does not overwrite
  the existing benchmark or generate fake patent derivatives.
- `data_quality.py`: structural validation and SHA-256 dataset manifest helper.
- `requirements-upgrade.txt`: compatible dependency constraints.
- `patches/`: manual patches for search engine and Streamlit security/wording.
- `tests/`: basic validation tests.

## Install

Back up your repository first. Copy the replacement files into the project root.
Do not delete your current CSV/JSON files. The replacement benchmark generator writes
new `*_template` files and leaves existing data untouched.

Install dependencies:

```bash
pip install -r requirements-upgrade.txt
```

## Important migration steps

1. Run `python create_benchmark_data.py`.
2. Populate `data/verified_patents_schema_template.csv` using genuine source records.
   Keep `record_type`, `verification_status`, `source_dataset`, and source IDs.
3. Independently annotate benchmark queries. Use `split` values `train`, `validation`,
   and `test`; only set `verification_status` to `expert_verified` after independent
   review. Keep patent-family groups in a single partition.
4. Create training triplets only from the training partition. Every row must contain
   `positive_id`, `negative_id`, and `split: train`.
5. Run validation evaluation using `split="validation"`. Select hyperparameters there.
6. Run final evaluation using `split="test"` only once the test judgments are frozen.
7. The existing legacy benchmark will intentionally fail the new evaluator's strict
   checks. This is a safety feature, not a runtime bug.

## API compatibility

`evaluate_engine_benchmarks(engine, path)` still returns `(summary_df, sweep_df)`,
but now defaults to `split="test"` and requires expert-verified labels.
For a temporary code-debugging smoke test only, call
`evaluate_engine_benchmarks(engine, path, allow_unverified=True)`. Do not report
those results as research results.

`PatentModelTrainer.train(...)` retains the result keys expected by the dashboard.
Legacy training data without `split="train"` is rejected unless
`allow_legacy_data=True`; this opt-in is only for debugging and is not scientifically
valid training evidence.

## Dataset warning

The current Hugging Face abstract-classification source is not a full patent
bibliographic dataset. The updated downloader labels its output as abstract-only,
unverified source records. Do not interpret `SOURCE_ROW_*` as patent numbers or use
those records for claim anticipation analysis.

## App integration still required

The full `app.py` is not replaced because it contains the project's dashboard layout.
Apply `patches/app_security_and_wording.patch` manually, then test each page. In
particular, avoid interpolating user-controlled claims or uploaded patent text into
HTML passed to `st.markdown(..., unsafe_allow_html=True)`. Use `st.write`, `st.text`,
`st.code`, or escaped text instead.

## Validation

```bash
python -m pytest tests
python -m py_compile trainer.py evaluator.py download_uspto.py create_benchmark_data.py data_quality.py
```

This pack does not certify patent authenticity, legal novelty, anticipation, or
obviousness. Those require source verification and appropriate expert review.
