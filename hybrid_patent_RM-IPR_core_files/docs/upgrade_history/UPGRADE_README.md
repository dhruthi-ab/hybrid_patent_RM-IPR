# Hybrid Patent Research Upgrade — Merge-Ready Overlay

This ZIP contains selected files from `final_research_validated_complete.zip`.
It is an overlay for your existing project, not a replacement for your whole
GitHub repository and not an automatic Git merge.

## How to integrate

1. Back up or commit your current project.
2. Extract this ZIP into a temporary folder.
3. Compare each file with the same path in your existing repository.
4. Copy/merge the files while preserving the folder structure.
5. Do not blindly overwrite files that contain local changes or earlier fixes.
6. Install/update dependencies from `requirements.txt` in your project environment.
7. Run your project's tests, then rerun the experiments before relying on saved results.

## Included upgrade areas

- HUPD patent-data ingestion and the 5,200-record dataset.
- Claim mapping implementation and its 120-example validation dataset/results.
- PatentSBERTa comparison runner and saved comparison outputs.
- Scalability benchmark runner and saved results.
- Supporting retrieval, evaluation, provenance and query-analysis modules.

## Important limitations

- The reviewer CSVs are intentionally not included as completed evidence:
  independent two-reviewer annotation was still pending in the source ZIP.
- The HUPD provenance file reports missing fields such as patent-family IDs,
  assignees and citations. Do not describe those fields as complete.
- `human_qrels_real_benchmark.json` is included because the comparison runner
  expects it, but its judgments must not be described as independently
  human-validated until the review process is actually completed.
- The local fine-tuned model directory (`models/patent_hybrid_finetuned`)
  was not present in the source ZIP. The model comparison runner may therefore
  need that model added or its configuration adjusted.
- Saved CSV/JSON results are historical outputs. Rerun experiments to verify
  them in your own environment.

## Suggested first checks

- Confirm the source dataset and provenance paths.
- Confirm that your local fine-tuned model is available, if required.
- Run the test suite in your full project.
- Run the claim-mapping evaluation.
- Run the scale benchmark.
- Run the PatentSBERTa comparison with network access if the model is not cached.

This package does not modify or upload anything to GitHub.
