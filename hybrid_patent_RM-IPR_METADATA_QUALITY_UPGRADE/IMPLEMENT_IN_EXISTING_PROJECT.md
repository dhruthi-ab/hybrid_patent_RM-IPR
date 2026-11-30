# Implementing this add-on in `hybrid_patent_RM-IPR`

## Constraint

This package is designed for the requirement:

> Do not change anything in the existing project.

Therefore, do not overwrite:
- `download_uspto.py`
- `app.py`
- `search_engine.py`
- `requirements.txt`
- existing data files
- existing models/cache

## Safe implementation

Extract this ZIP into the repository root. It adds new files only.

### 1. Install add-on dependencies

```bat
pip install -r requirements-metadata-addon.txt
```

### 2. Audit the current generated dataset

```bat
python audit_existing_dataset.py ^
  --source data\uspto_patents_large.csv ^
  --report data\metadata_audit_current.csv
```

This produces an audit. It does not alter `data\uspto_patents_large.csv`.

### 3. Download an authoritative export separately

Use the USPTO PatentsView Open Data Portal / official dataset export appropriate to your research scope. Keep the downloaded file unchanged.

### 4. Normalize the authoritative export

Example:

```bat
python upgrade_metadata.py ^
  --source "data\metadata_raw\official_patent_export.csv" ^
  --output "data\verified\patents_verified.csv" ^
  --source-name "USPTO PatentsView" ^
  --retrieval-date "2026-11-30T00:00:00Z"
```

### 5. Point your new/experimental workflow at the verified derivative

The existing application can remain unchanged. Use the new normalized CSV for any new research pipeline or dashboard.

## Why this is safer

The current repository's downloader labels its generated records as real USPTO patent records even though it constructs publication IDs, claims, dates, assignee/inventor values, CPC-like values and source URLs. The new pipeline deliberately refuses to generate those values.

The repository can therefore remain runnable while the research dataset is upgraded separately.
