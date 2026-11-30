"""Download an abstract-only patent-classification dataset without fabricating metadata.

IMPORTANT: ccdv/patent-classification is a classification dataset, not a complete
authoritative patent-record feed. This script therefore does NOT invent patent
numbers, titles, claims, inventors, assignees, filing dates, or Google Patents URLs.
Rows are explicitly marked as abstract-only source records, not verified patents.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd

DATASET_URL = (
    "https://huggingface.co/datasets/ccdv/patent-classification/"
    "resolve/main/abstract/validation-00000-of-00001.parquet"
)
CPC_MAPPING = {
    0: ("A", "Human Necessities"), 1: ("B", "Operations and Transport"),
    2: ("C", "Chemistry and Metallurgy"), 3: ("D", "Textiles and Paper"),
    4: ("E", "Fixed Constructions"), 5: ("F", "Mechanical Engineering"),
    6: ("G", "Physics and Computing"), 7: ("H", "Electricity and Electronics"),
    8: ("Y", "Emerging Technologies"),
}

def download_and_format(n_samples=1000, out_path="data/uspto_patents_large.csv"):
    print("Downloading abstract-only patent classification records; not full USPTO records.")
    try:
        raw = pd.read_parquet(DATASET_URL)
    except Exception as exc:
        raise RuntimeError(f"Dataset download failed: {exc}") from exc
    if "text" not in raw.columns or "label" not in raw.columns:
        raise ValueError(f"Unexpected source schema: {list(raw.columns)}")
    if n_samples and n_samples < len(raw):
        raw = raw.sample(n=int(n_samples), random_state=42)
    rows = []
    for source_index, row in raw.iterrows():
        abstract = str(row["text"]).strip()
        if not abstract:
            continue
        label = int(row["label"])
        cpc, domain = CPC_MAPPING.get(label, ("", "Unmapped"))
        rows.append({
            # Surrogate source row key; deliberately NOT represented as a patent number.
            "patent_id": f"SOURCE_ROW_{source_index}",
            "title": "",
            "abstract": abstract,
            "claims": "",
            "cpc_class": cpc,
            "ipc_section": domain,
            "filing_date": "",
            "assignee": "",
            "inventor": "",
            "source_url": DATASET_URL,
            "record_type": "abstract_only_classification_record",
            "verification_status": "unverified",
            "source_dataset": "ccdv/patent-classification",
            "source_record_id": str(source_index),
        })
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8")
    print(f"Saved {len(rows)} abstract-only records to {out}")
    print("No patent bibliographic fields or claims were fabricated.")
    return str(out)

if __name__ == "__main__":
    download_and_format()
