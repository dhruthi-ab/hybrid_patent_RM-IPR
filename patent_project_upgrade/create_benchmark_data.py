"""Create safe templates for independently annotated patent retrieval benchmarks.

This replacement intentionally does not fabricate patents, relevance labels, or
training examples. It preserves existing project data and writes templates only.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

def generate_data():
    data = Path("data")
    data.mkdir(exist_ok=True)
    query_template = [{
        "query_id": "REPLACE_WITH_UNIQUE_ID",
        "query": "REPLACE_WITH_NATURAL_LANGUAGE_INVENTION_QUERY",
        "split": "train",
        "domain": "REPLACE_WITH_DOMAIN",
        "relevant_ids": [],
        "verification_status": "pending",
        "annotator_ids": [],
        "annotation_guideline_version": "1.0",
        "notes": "Add only independently reviewed relevant patent IDs. Do not label by title-string matching."
    }]
    triplet_template = [{
        "anchor": "REPLACE_WITH_TRAINING_QUERY",
        "positive": "REPLACE_WITH_VERIFIED_RELEVANT_PATENT_TEXT",
        "negative": "REPLACE_WITH_REVIEWED_NONRELEVANT_HARD_NEGATIVE",
        "positive_id": "VERIFIED_POSITIVE_PATENT_ID",
        "negative_id": "VERIFIED_NEGATIVE_PATENT_ID",
        "split": "train",
        "verification_status": "expert_verified",
        "negative_mining": "manual_or_documented_method"
    }]
    (data / "benchmark_queries_template.json").write_text(
        json.dumps(query_template, indent=2), encoding="utf-8")
    (data / "patent_training_pairs_template.json").write_text(
        json.dumps(triplet_template, indent=2), encoding="utf-8")
    schema = pd.DataFrame(columns=[
        "patent_id", "title", "abstract", "claims", "cpc_class", "ipc_section",
        "filing_date", "publication_date", "assignee", "inventor", "source_url",
        "family_id", "record_type", "verification_status", "source_dataset",
        "source_record_id"
    ])
    schema.to_csv(data / "verified_patents_schema_template.csv", index=False)
    print("Created annotation templates. Existing datasets were not overwritten.")
    print("Do not mark records expert_verified until independent review is complete.")

if __name__ == "__main__":
    generate_data()
