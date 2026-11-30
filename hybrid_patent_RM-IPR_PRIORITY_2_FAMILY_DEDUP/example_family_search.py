
"""
Example using the existing project's HybridPatentSearch without editing it.

Run from the repository root after extracting this add-on.
"""

from search_engine import HybridPatentSearch
from patent_family_upgrade import FamilyAwarePatentSearch

DATASET = "data/verified/patents_verified.csv"

base_engine = HybridPatentSearch(
    csv_path=DATASET,
    enable_cross_encoder=True,
)

family_search = FamilyAwarePatentSearch(
    base_engine,
    oversample_factor=5,
    max_members_per_family=1,
)

results, analysis = family_search.search(
    query="wireless sensor system for monitoring equipment",
    top_k=10,
    lexical_weight=0.5,
    mode="neural_rerank",
    ipc_filter=None,
    top_candidates_for_rerank=20,
)

print("\nFamily-deduplicated results:")
columns = [
    c for c in [
        "patent_id",
        "title",
        "family_id",
        "hybrid_score",
        "rerank_score",
        "family_representative",
    ]
    if c in results.columns
]
print(results[columns].to_string(index=False))

print("\nFamily statistics:")
print(analysis.get("family_deduplication", {}))
