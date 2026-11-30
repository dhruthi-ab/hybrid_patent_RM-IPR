
# Implement Priority 2 without changing existing files

## 1. Extract

Extract this ZIP into the root of:

```text
hybrid_patent_RM-IPR
```

Do not replace existing files.

## 2. Install

```bat
pip install -r requirements-family-addon.txt
```

## 3. Test

```bat
python tests\test_family_dedup.py
```

Expected:

```text
All family dedup tests passed.
```

## 4. Use the wrapper

```python
from search_engine import HybridPatentSearch
from patent_family_upgrade import FamilyAwarePatentSearch

base_engine = HybridPatentSearch(
    csv_path="data/verified/patents_verified.csv",
    enable_cross_encoder=True,
)

search = FamilyAwarePatentSearch(
    base_engine,
    oversample_factor=5,
    max_members_per_family=1,
)

results, analysis = search.search(
    query="your patent query",
    top_k=10,
    mode="neural_rerank",
)
```

## 5. Exact ordering

If the requested `top_k` is 10 and the oversampling factor is 5:

```text
candidate_k = 50
```

The existing engine is asked for those 50 ranked candidates.

The existing engine's cross-encoder branch re-ranks candidates before the final sort/top-k operation. The wrapper receives that ranked pool, performs family deduplication, and then selects the final 10.

This means a lower-ranked member of the same family cannot displace the family's higher-ranked representative.

## 6. Family metadata

Use an authoritative `family_id`, `simple_family_id`, or equivalent source-backed family field.

If there is no family field, the add-on cannot reliably determine family relationships and therefore keeps records independent.

Do not infer family membership from title similarity, embeddings, assignee, inventor, CPC/IPC, or numbering patterns.

## 7. Existing dashboard

This add-on deliberately does not edit `app.py` or `search_engine.py`.

The original dashboard remains unchanged.

The `example_family_search.py` file shows the safe integration point for a new/parallel workflow.
