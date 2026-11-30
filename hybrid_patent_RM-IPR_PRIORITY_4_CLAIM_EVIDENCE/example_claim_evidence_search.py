from claim_evidence_upgrade import ClaimEvidenceSearch
engine = ClaimEvidenceSearch(patent_data_path="data/patents.csv", model_name="all-MiniLM-L6-v2")
results, analysis = engine.search(query="your invention text", top_k=10, claims_text="your claim text")
for item in analysis.get("claim_evidence", []):
    print("=" * 80)
    print("Claim element:", item["limitation_text"])
    print("Similarity:", item["similarity_score"])
    print("Indicator:", item["evidence_indicator"])
    print("Source patent:", item["source_patent_id"])
    print("Source field:", item["source_field_label"])
    print("Matching passage:", item["matching_passage"])
    print("Legal conclusion:", item["legal_conclusion"])
