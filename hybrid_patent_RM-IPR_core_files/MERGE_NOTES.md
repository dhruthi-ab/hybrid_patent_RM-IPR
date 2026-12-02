# Merged project package

This package uses `final_research_validated_complete.zip` as the canonical, latest project snapshot for code, tests, data, configuration, and results. Older ZIPs were not overlaid onto the code because they contain earlier versions of files with the same names.

## Source archives used

- `final_research_validated_complete.zip` — canonical project snapshot; its files are placed at the ZIP root in their original paths.
- `all_5_priorities_complete_upgrade.zip` — only `UPGRADE_IMPLEMENTATION_GUIDE.md` retained under `docs/upgrade_history/`.
- `next_5_priorities_complete_upgrade1.zip` — only `NEXT_5_PRIORITIES_UPGRADE_GUIDE.md` retained under `docs/upgrade_history/`.
- `all_6_validation_tasks_complete.zip` — only `VALIDATION_PHASE_COMPLETE_GUIDE.md` retained under `docs/upgrade_history/`.
- `hybrid_patent_research_upgrade_overlay.zip` — only `UPGRADE_README.md` and `INTEGRATION_MANIFEST.csv` retained under `docs/upgrade_history/`. Its code/data/results files were already represented in the canonical snapshot.

## Merge policy

- Duplicate paths were not combined blindly. The versions from `final_research_validated_complete.zip` were kept because this is the latest named validation snapshot.
- Earlier copies of `app.py`, `search_engine.py`, `claim_mapper.py`, `evaluator.py`, `README.md`, tests, and result files were not included.
- The package keeps the canonical `data/`, `configs/`, `tests/`, and `results/` directories, including the validation reports and figures.
- No claim is made that the benchmark annotations are independently human-reviewed; consult the reports and reviewer annotation templates.

## Verification note

The ZIP archive integrity was checked after creation. A local pytest attempt could not collect tests because the current environment does not have the `rank_bm25` dependency installed. Install the packages listed in `requirements.txt` before running tests.

## GitHub use

Extract this ZIP and upload its contents to the repository root (do not upload only this ZIP as a nested file). Back up the current repository first. Keep any unrelated project files only after checking that they are not required by your app or workflow.
