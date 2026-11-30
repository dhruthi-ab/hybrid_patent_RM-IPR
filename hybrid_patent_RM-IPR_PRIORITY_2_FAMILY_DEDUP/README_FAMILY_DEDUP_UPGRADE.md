
# Priority 2 — Patent Family Deduplication Add-on

This add-on implements patent-family deduplication **after the existing search engine has finished ranking/re-ranking candidates and before the final `top_k` list is returned**.

It is designed for `hybrid_patent_RM-IPR` while respecting the requirement not to modify or overwrite existing project files.

The current repository's `HybridPatentSearch.search()` performs optional cross-encoder reranking and then sorts by `hybrid_score` before taking `top_k`. This add-on wraps the existing engine, requests an expanded candidate pool, lets the existing engine complete its ranking/re-ranking, then removes duplicate family members and finally selects the requested `top_k`. citehttps://github.com/dhruthi-ab/hybrid_patent_RM-IPR/blob/main/search_engine.py

## Pipeline

```text
User query
    ↓
Existing HybridPatentSearch
    ↓
Existing lexical + semantic retrieval
    ↓
Existing cross-encoder re-ranking (when enabled)
    ↓
Expanded ranked candidate list
    ↓
NEW: family deduplication
    ↓
Keep highest-ranked member from each explicit family
    ↓
Final top_k
```

For `top_k=10` and `oversample_factor=5`, the wrapper asks the existing engine for up to 50 ranked candidates before family deduplication.

## Family-ID policy

Deduplication is only applied when an explicit family identifier exists.

The add-on does **not** infer families from:
- similar titles
- similar abstracts
- embeddings
- same assignee
- same inventor
- same CPC/IPC code
- similar patent numbers

Missing family IDs remain independent records and are never all collapsed into one "unknown" family.

This is deliberately conservative: a family relationship should come from source-backed metadata rather than an invented similarity rule.

## Files

- `patent_family_upgrade/dedup.py` — family deduplication logic
- `patent_family_upgrade/search_wrapper.py` — non-invasive wrapper around the existing search engine
- `patent_family_upgrade/__init__.py`
- `example_family_search.py` — example using the existing `HybridPatentSearch`
- `tests/test_family_dedup.py` — unit tests
- `requirements-family-addon.txt`
- `IMPLEMENT_FAMILY_DEDUP.md`

## Installation

Extract this ZIP into the existing repository root:

```text
hybrid_patent_RM-IPR/
```

Then:

```bat
pip install -r requirements-family-addon.txt
```

The existing `requirements.txt` is not changed.

## Example

```python
from search_engine import HybridPatentSearch
from patent_family_upgrade import FamilyAwarePatentSearch

base = HybridPatentSearch(
    csv_path="data/verified/patents_verified.csv",
    enable_cross_encoder=True,
)

search = FamilyAwarePatentSearch(
    base,
    oversample_factor=5,
    max_members_per_family=1,
)

results, analysis = search.search(
    query="wireless sensor system",
    top_k=10,
    lexical_weight=0.5,
    mode="neural_rerank",
)

print(results[["patent_id", "family_id", "hybrid_score"]])
```

## Representative selection

When several ranked records have the same explicit family ID:

1. Preserve the existing ranking order.
2. Keep the highest-ranked member.
3. Suppress later members of that family.
4. Continue until the requested `top_k` unique-family results are collected.

Thus the family representative is selected by the existing retrieval/re-ranking result, not arbitrary row order.

## Output metadata

The wrapper adds:

- `family_dedup_applied`
- `family_rank_before_dedup`
- `family_representative`

All original result columns are retained.

## Important limitation

This ZIP does not modify `app.py` or `search_engine.py`. Your original dashboard remains unchanged.

For the family feature to be used in a dashboard, the dashboard must instantiate `FamilyAwarePatentSearch` rather than calling `HybridPatentSearch.search()` directly. The supplied example shows that integration point without editing existing files.
