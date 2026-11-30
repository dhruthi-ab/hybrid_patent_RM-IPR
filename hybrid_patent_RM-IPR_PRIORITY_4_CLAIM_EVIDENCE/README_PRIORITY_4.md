# Priority 4 — Improve Claim Comparison Reliability

This is an additive-only upgrade for `hybrid_patent_RM-IPR`.

The current repository's claim-analysis function uses sentence embeddings, cosine similarity, thresholds, and legal-sounding labels such as `Anticipated (Disclosed)`, `Partially Disclosed / Obvious Variant`, and `Novel Claim Element (Inventive Step)`. It also returns a prior-art excerpt. This upgrade replaces those semantics in the new workflow with **similarity-based evidence indicators** and explicitly shows the matching source passage and its source field.

## New indicators

- Strong similarity-based evidence
- Related similarity-based evidence
- Low similarity-based evidence
- No source passage available

The output explicitly sets `legal_conclusion = False` and includes a disclaimer that similarity scores do not establish anticipation, obviousness, novelty, inventive step, or patentability.

## Source provenance

For each match, the upgrade returns:

- source patent ID
- source field (`Claims`, `Abstract`, `Description`, or `Indexed text`)
- matching source passage
- source URL when available
- similarity score

If no source text exists, it reports `NO_SOURCE_PASSAGE` rather than inventing evidence.

## Existing-project safety

This ZIP adds only new files. It does **not** modify or overwrite:

- `app.py`
- `search_engine.py`
- `requirements.txt`
- datasets
- models
- cache

## Install

From the repository root:

```bat
pip install -r requirements-priority4.txt
```

Then use `ClaimEvidenceSearch` from `claim_evidence_upgrade` in a new workflow or dashboard entry point.

## Basic usage

```python
from claim_evidence_upgrade import ClaimEvidenceSearch

engine = ClaimEvidenceSearch(
    patent_data_path="data/patents.csv",
    model_name="all-MiniLM-L6-v2",
)

results, analysis = engine.search(
    query="your invention text",
    top_k=10,
    claims_text="your claim text",
)

for row in analysis["claim_evidence"]:
    print(row["limitation_text"])
    print(row["similarity_score"])
    print(row["evidence_indicator"])
    print(row["matching_passage"])
    print(row["source_patent_id"])
    print(row["source_field_label"])
```

## Important limitation

The current repository sends only `results.iloc[0]` into its claim-analysis routine. This add-on follows that behavior so it remains a focused, non-invasive Priority 4 upgrade. A later upgrade can perform evidence matching for every top-N patent.
