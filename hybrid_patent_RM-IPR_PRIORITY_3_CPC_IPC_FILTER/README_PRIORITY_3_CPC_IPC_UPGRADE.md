
# Priority 3 — CPC/IPC Classification Filtering Add-on

This add-on upgrades classification handling for the existing
`hybrid_patent_RM-IPR` project without modifying or overwriting existing files.

The current repository's search engine accepts a single `ipc_filter` and applies
case-insensitive text matching to the `ipc_section` field. It also supplies
default values when classification columns are missing. The new add-on instead
works with explicit CPC/IPC symbols, supports multiple codes, exact matching,
hierarchical prefix matching, strict filtering or optional score boosting, and
reports when a strict classification filter produces no results.
See the current repository's `search_engine.py`:
https://github.com/dhruthi-ab/hybrid_patent_RM-IPR/blob/main/search_engine.py

## New capabilities

### 1. Actual CPC/IPC symbols

Examples accepted by the parser include:

```text
CPC: G06F3/01
CPC: G06F
IPC: H04L12/00
IPC: H04L
```

Spaces and common separators are normalized conservatively.

### 2. Exact matching

With:

```text
G06F3/01
```

an exact classification value such as `G06F3/01` matches.

A broader code such as `G06F` is not treated as an exact match.

### 3. Hierarchical prefix matching

With prefix matching enabled:

```text
G06F
```

can match more specific source classifications such as:

```text
G06F3/01
G06F3/02
G06F16/00
```

This is a string-prefix hierarchy, not an invented taxonomy. The source dataset
must contain actual classification symbols.

### 4. Multiple codes

Pass a list or comma/semicolon-separated string:

```text
["G06F3/01", "H04L12/00"]
```

By default this uses OR semantics: a patent matching any requested code qualifies.

`match_all=True` is available when a record must match every requested code.

### 5. Optional boost instead of exclusion

Two modes are available:

```text
filter_mode="strict"
```

Only classification matches remain.

```text
filter_mode="boost"
```

All retrieval results remain eligible, but matching classifications receive a
score boost. Nonmatching patents are not automatically removed.

### 6. No-result reporting

Strict filtering reports:

```text
classification_filter_status = "no_matches"
```

when no candidate matches.

It also reports:
- requested codes
- number of candidate records
- number of matching records
- number removed
- matching mode
- CPC/IPC columns detected

This prevents an empty result from being silently interpreted as "no prior art
exists."

## Files

```text
patent_classification_upgrade/
    classifier.py
    search_wrapper.py
    __init__.py

example_classification_search.py
tests/
    test_classifier.py
    test_search_wrapper.py

requirements-classification-addon.txt
IMPLEMENT_PRIORITY_3.md
README_PRIORITY_3_CPC_IPC_UPGRADE.md
```

## Important data-quality rule

This add-on does not manufacture CPC or IPC codes.

If your dataset has no real CPC/IPC columns, the classification filter cannot
make reliable classification decisions.

That is particularly important for the metadata-quality issue addressed by
Priority 1.

## Installation

Extract the ZIP into the root of your existing repository and run:

```bat
pip install -r requirements-classification-addon.txt
```

Your existing `requirements.txt`, `search_engine.py`, and `app.py` are not
changed.

## Example

```python
from search_engine import HybridPatentSearch
from patent_classification_upgrade import ClassificationAwarePatentSearch

base = HybridPatentSearch(
    csv_path="data/verified/patents_verified.csv",
    enable_cross_encoder=True,
)

search = ClassificationAwarePatentSearch(
    base,
    oversample_factor=10,
)

results, analysis = search.search(
    query="wireless sensor monitoring system",
    top_k=10,
    mode="neural_rerank",
    classification_codes=["G06F3/01", "H04L12/00"],
    classification_type="auto",
    match_mode="prefix",
    filter_mode="strict",
)

print(results)
print(analysis["classification"])
```

## Boost example

```python
results, analysis = search.search(
    query="wireless sensor monitoring system",
    top_k=10,
    mode="neural_rerank",
    classification_codes=["H04L"],
    filter_mode="boost",
    boost=0.10,
)
```

The boosted results contain:

```text
classification_match
classification_match_type
classification_boost
classification_score
```

The wrapper preserves the original search score and adds a classification
component rather than pretending the classification score is a probability.

## Integration position

The wrapper uses this sequence:

```text
Existing HybridPatentSearch retrieval/reranking
            ↓
Expanded candidate pool
            ↓
CPC/IPC exact/prefix evaluation
            ↓
Strict filtering OR score boost
            ↓
Final top_k
```

An expanded candidate pool is used so classification filtering has more
candidates to work with than the final requested `top_k`.

For very strict research retrieval, a direct modification of the underlying
retrieval engine would be more computationally efficient, but that would
violate your current requirement not to modify existing project files. This
add-on therefore uses a non-invasive wrapper.

## No-result behavior

Strict mode does not claim that no prior art exists.

It reports that no candidate in the retrieved candidate pool matched the
requested classification codes.

That distinction is important for research interpretation.
