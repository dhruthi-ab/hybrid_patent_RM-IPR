# Patent Metadata Quality Upgrade — Additive Only

## Purpose

This add-on fixes the metadata-quality problem in the existing `hybrid_patent_RM-IPR` project **without changing or overwriting any existing project file**.

The current repository's `download_uspto.py` downloads the `ccdv/patent-classification` Hugging Face abstract dataset and then constructs `pat_id`, `claims`, `cpc_class`, `filing_date`, `assignee`, `inventor`, and `source_url` in code. Those generated fields must not be represented as verified USPTO metadata. See the current repository file for the exact generation logic.

This add-on therefore uses a **do-not-invent** policy:

- Original source data is preserved.
- Existing files are never overwritten.
- Publication/patent identifiers are accepted only from source metadata or an explicitly supplied authoritative export.
- Family identifiers are never guessed from title/abstract similarity.
- CPC/IPC values are never assigned from a generic label-to-section mapping.
- Claims are never fabricated.
- Filing/publication/priority dates are never generated.
- Assignee/inventor names are never generated.
- Every normalized document receives source and retrieval-time provenance.
- Records with missing or suspicious metadata are flagged instead of being silently "fixed".

## Recommended authoritative source

For U.S. research data, the USPTO currently provides PatentsView data through its Open Data Portal. USPTO states that the PatentsView offerings include granted patents from 1976 to present and pre-grant publications from 2001 to present, with fields covering classifications, inventors, assignees and other bibliographic information.

USPTO source:
https://www.uspto.gov/ip-policy/economic-research/patentsview/data

The USPTO also provides patent document authority files listing valid U.S. document numbers and kind codes:
https://www.uspto.gov/patents/search/patent-document-authority-files

## What this ZIP adds

- `patent_metadata_upgrade/validator.py`
  - Detects generated/synthetic-looking metadata.
  - Validates identifiers, dates, classifications and provenance.
- `patent_metadata_upgrade/normalizer.py`
  - Normalizes an authoritative export into the project's retrieval schema.
  - Preserves the raw source columns.
  - Adds provenance columns.
- `patent_metadata_upgrade/manifest.py`
  - Creates a source/retrieval manifest for every ingested file.
- `upgrade_metadata.py`
  - Command-line entry point.
- `run_metadata_upgrade.bat`
  - Windows launcher.
- `data/metadata_source_manifest_template.csv`
  - Provenance template.
- `data/verified_patent_schema.csv`
  - Example output schema only; it is not a patent dataset.

## Important implementation rule

Do **not** replace the existing `download_uspto.py`.

Leave the existing project untouched and use this add-on as a separate ingestion/validation stage:

1. Obtain an official/authoritative export.
2. Keep that raw file unchanged.
3. Run this add-on against the raw export.
4. Review the validation report.
5. Use the normalized verified output as the dataset for the new research workflow.
6. Keep the source manifest with the dataset.

The original dashboard can continue to run exactly as before.

## Windows installation

From the existing repository root after extracting this ZIP:

```bat
pip install -r requirements-metadata-addon.txt
```

Then:

```bat
python upgrade_metadata.py --source "path\to\official_export.csv" --output "data\verified\patents_verified.csv"
```

To validate an existing corpus without treating it as verified:

```bat
python upgrade_metadata.py --source "data\uspto_patents_large.csv" --output "data\verified\patents_audited.csv"
```

The second command **does not make the existing synthetic/generated fields authoritative**. It audits them and marks them as needing replacement.

## Output files

For an input such as:

`official_export.csv`

the tool creates:

- `patents_verified.csv` — normalized dataset
- `patents_verified.validation.csv` — row-level validation findings
- `patents_verified.manifest.json` — source and retrieval provenance

The raw source file is never modified.

## Expected core fields

The normalizer looks for common aliases for:

- publication/patent identifier
- application identifier
- family identifier
- title
- abstract
- claims
- priority date
- filing date
- publication date
- CPC
- IPC
- inventors
- assignees
- citations
- source URL

If a field is absent, it remains blank and the validation report records that it is missing. The software does not manufacture a value.

## Family identifier policy

A family ID is considered usable only when supplied by the source dataset or an explicit authoritative mapping.

The add-on does **not** infer a family from:
- similar titles
- similar abstracts
- shared keywords
- embeddings
- same assignee
- same inventor

That prevents false family relationships.

## CPC/IPC policy

The add-on accepts CPC/IPC values from source columns and performs format checks. It does not convert a broad text label such as "Physics & Computing" into a CPC code.

## Claims policy

Claims are treated as source text. Missing claims remain missing.

A generated template claim such as:

`An apparatus for ... comprising: a control system ...`

is flagged as synthetic-looking and is not treated as authoritative.

## Provenance policy

Every output row gets:

- `metadata_source`
- `source_dataset`
- `source_retrieved_at_utc`
- `metadata_status`
- `verification_notes`

The manifest also records:
- absolute source path
- SHA-256 of the raw input
- retrieval timestamp supplied by the operator
- processing timestamp
- record count
- output path

For a downloaded source, the operator should enter the actual retrieval date in the manifest. The tool records the processing time automatically but does not pretend that this is the source's original publication date.

## Research boundary

This add-on improves data provenance and metadata integrity. It does not by itself establish patent validity, novelty, infringement, family/legal status, or patentability. Human/legal review remains necessary for those determinations.
