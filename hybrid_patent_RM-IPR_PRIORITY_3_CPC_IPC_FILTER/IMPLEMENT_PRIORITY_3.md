
# Implement Priority 3 — CPC/IPC filtering

## Constraint

This package is additive. It does not replace or modify:

- `search_engine.py`
- `app.py`
- `requirements.txt`
- existing datasets
- models
- cache

## 1. Extract the ZIP

Extract into the root of:

```text
hybrid_patent_RM-IPR
```

## 2. Install

```bat
pip install -r requirements-classification-addon.txt
```

## 3. Run tests

```bat
python tests\test_classifier.py
python tests\test_search_wrapper.py
```

Expected:

```text
All classifier tests passed.
All wrapper tests passed.
```

## 4. Use in a new/parallel workflow

```python
from search_engine import HybridPatentSearch
from patent_classification_upgrade import ClassificationAwarePatentSearch

base = HybridPatentSearch(
    csv_path="data/verified/patents_verified.csv",
    enable_cross_encoder=True,
)

search = ClassificationAwarePatentSearch(base, oversample_factor=10)

results, analysis = search.search(
    query="wireless communication sensor",
    top_k=10,
    mode="neural_rerank",
    classification_codes=["H04L", "G06F3/01"],
    classification_type="auto",
    match_mode="prefix",
    filter_mode="strict",
)
```

## 5. Strict mode

```text
filter_mode="strict"
```

Only records matching at least one requested code are returned (OR semantics).

For all requested codes:

```text
match_all=True
```

## 6. Boost mode

```text
filter_mode="boost"
boost=0.10
```

Matching patents receive an additive classification score boost. Nonmatching
patents remain eligible.

The result contains:

- `classification_match`
- `classification_match_type`
- `classification_matched_codes`
- `classification_boost`
- `classification_score`

## 7. Exact vs hierarchical

Exact:

```text
match_mode="exact"
G06F3/01
```

Prefix:

```text
match_mode="prefix"
G06F
```

Prefix matching is based on the normalized source symbol string. It does not
claim a legal classification relationship beyond that hierarchy representation.

## 8. No-results behavior

When strict mode finds no matching candidate, inspect:

```python
analysis["classification"]
```

Example:

```python
{
    "status": "no_matches",
    "match_count": 0,
    ...
}
```

The wrapper also provides:

```python
analysis["classification_no_results_message"]
```

when applicable.

This means "no retrieved candidate matched the classification", not "no
relevant patent exists anywhere."

## 9. Data requirement

Use actual source-backed CPC/IPC fields.

Do not rely on the old generic fallback classification values from the original
engine for research-quality filtering. Priority 1's metadata upgrade should
preferably be implemented first.
