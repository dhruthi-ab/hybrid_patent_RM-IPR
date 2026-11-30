
"""
Priority 3 example.

Run from the existing hybrid_patent_RM-IPR repository root after extracting
this add-on. Existing project files are not modified.
"""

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

# Strict hierarchical matching:
results, analysis = search.search(
    query="wireless communication sensor monitoring",
    top_k=10,
    mode="neural_rerank",
    classification_codes=["H04L", "G06F3/01"],
    classification_type="auto",
    match_mode="prefix",
    filter_mode="strict",
)

print("\nSTRICT CPC/IPC RESULTS")
print(results.to_string(index=False))
print("\nCLASSIFICATION REPORT")
print(analysis["classification"])

# Optional boost mode:
boosted, boost_analysis = search.search(
    query="wireless communication sensor monitoring",
    top_k=10,
    mode="neural_rerank",
    classification_codes=["H04L"],
    classification_type="auto",
    match_mode="prefix",
    filter_mode="boost",
    boost=0.10,
)

print("\nBOOSTED RESULTS")
print(boosted.to_string(index=False))
print("\nBOOST REPORT")
print(boost_analysis["classification"])
