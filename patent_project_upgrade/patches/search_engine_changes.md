# Search engine changes to apply to `search_engine.py`

The full module has UI-facing contracts, so apply these targeted changes rather than
blindly replacing it with a differently shaped implementation.

## 1. Truly lazy-load the Cross-Encoder

In `__init__`, replace the block that immediately constructs `CrossEncoder(...)`
with only:

```python
self._cross_encoder = None
self.cross_encoder_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
```

Add:

```python
def _get_cross_encoder(self):
    if self._cross_encoder is None:
        self._cross_encoder = CrossEncoder(self.cross_encoder_name)
    return self._cross_encoder
```

In `search()`, inside `if mode == "neural_rerank"...`, call
`cross_encoder = self._get_cross_encoder()` and then
`cross_encoder.predict(pairs)`.

## 2. Empty domain filter must not search the full corpus

Replace:

```python
if match_mask.any():
    indices = np.where(match_mask)[0]
```

with:

```python
if not match_mask.any():
    empty = self.patents.iloc[0:0].copy()
    return empty, {
        "risk_score": 0.0,
        "risk_label": "No records in selected domain",
        "risk_color": "#64748B",
        "summary": "No records match the selected domain filter.",
        "claim_limitations": [],
        "overlapping_keywords": [],
        "distinctive_novel_keywords": [],
        "query_coords": [0.0, 0.0],
    }
indices = np.where(match_mask)[0]
```

## 3. Validate weights and K

At the beginning of `search()` after normalizing query:

```python
if not 0.0 <= float(lexical_weight) <= 1.0:
    raise ValueError("lexical_weight must be between 0 and 1")
top_k = max(1, min(int(top_k), len(self.patents)))
```

## 4. Remove legal-sounding novelty classifications

`_analyze_novelty()` currently turns a normalized retrieval score into a percentage
and labels it as a collision risk / novelty potential. This is not calibrated.
Keep the numeric field only for dashboard compatibility, but relabel it:

- `risk_label`: `"Retrieval overlap indicator (not a probability)"`
- `summary`: `"This score summarizes ranking similarity within the indexed corpus. It is not a patentability, novelty, anticipation, or legal-risk probability."`

Do not use labels such as "High Novelty Potential" based solely on retrieval scores.

## 5. Claim chart must not output legal verdicts

In `analyze_claim_limitations()`, replace status labels:
- `ANTICIPATED` -> `HIGH_SEMANTIC_SIMILARITY`
- `OBVIOUS_VARIANT` -> `PARTIAL_SEMANTIC_SIMILARITY`
- `NOVEL` -> `NO_CLOSE_PASSAGE_FOUND`

Descriptions must say "model similarity only; human review required". Include
`source_url`, `patent_id`, and the complete source passage in each limitation object.
Do not truncate the only stored copy of the evidence. If a display excerpt is needed,
store both `prior_art_passage` and `prior_art_excerpt`.

## 6. Compare against all retrieved references

Currently `search()` sends only `results.iloc[0]` to claim analysis. Build a list
of claim-evidence rows for every retrieved reference (for example top 5), preserving
patent ID and URL per row. Do not aggregate evidence from multiple references into
a single-reference anticipation conclusion.

## 7. Token-aware Cross-Encoder input

Do not truncate by a fixed number of words and claim that this equals a token limit.
Use the Cross-Encoder tokenizer and its maximum sequence length where available.
Keep a deterministic, documented text-selection strategy for long documents.

## 8. Embedding cache key

Include a SHA-256 digest of the actual normalized document text, model identifier
and revision, and preprocessing version. A path + mtime + row count is insufficient.

After changes, run the project's search smoke tests and compare outputs before and
after. Do not claim Cross-Encoder improvement without independent verified test labels.
