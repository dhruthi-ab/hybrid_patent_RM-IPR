
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from patent_classification_upgrade.search_wrapper import ClassificationAwarePatentSearch


class FakeEngine:
    def search(self, query, top_k=5, ipc_filter=None, **kwargs):
        df = pd.DataFrame([
            {"patent_id": "A", "cpc_class": "G06F3/01", "hybrid_score": 0.95},
            {"patent_id": "B", "cpc_class": "H04L12/00", "hybrid_score": 0.90},
            {"patent_id": "C", "cpc_class": "G06F16/00", "hybrid_score": 0.85},
        ]).head(top_k)
        return df, {"base": True}


def test_wrapper_applies_filter_and_final_top_k():
    search = ClassificationAwarePatentSearch(FakeEngine(), oversample_factor=10)

    out, analysis = search.search(
        query="test",
        top_k=1,
        classification_codes=["G06F"],
        classification_type="cpc",
        match_mode="prefix",
        filter_mode="strict",
    )

    assert out["patent_id"].tolist() == ["A"]
    assert analysis["classification"]["match_count"] == 2
    assert analysis["classification_candidate_k"] == 10


if __name__ == "__main__":
    test_wrapper_applies_filter_and_final_top_k()
    print("All wrapper tests passed.")
