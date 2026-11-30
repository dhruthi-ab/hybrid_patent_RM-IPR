
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from patent_family_upgrade.dedup import deduplicate_families


def test_highest_ranked_member_represents_family():
    df = pd.DataFrame([
        {"patent_id": "A", "family_id": "F1", "hybrid_score": 0.99},
        {"patent_id": "B", "family_id": "F1", "hybrid_score": 0.95},
        {"patent_id": "C", "family_id": "F2", "hybrid_score": 0.90},
        {"patent_id": "D", "family_id": "F3", "hybrid_score": 0.80},
    ])

    out, stats = deduplicate_families(df, top_k=3)

    assert out["patent_id"].tolist() == ["A", "C", "D"]
    assert stats["family_duplicates_removed"] == 1
    assert out["family_representative"].tolist() == [True, True, True]


def test_unknown_families_are_not_collapsed():
    df = pd.DataFrame([
        {"patent_id": "A", "family_id": "", "hybrid_score": 0.99},
        {"patent_id": "B", "family_id": "", "hybrid_score": 0.95},
        {"patent_id": "C", "family_id": "F2", "hybrid_score": 0.90},
    ])

    out, stats = deduplicate_families(df, top_k=3)

    assert out["patent_id"].tolist() == ["A", "B", "C"]
    assert stats["family_duplicates_removed"] == 0


def test_family_alias_is_normalized():
    df = pd.DataFrame([
        {"patent_id": "A", "simple_family_id": "F1", "hybrid_score": 0.99},
        {"patent_id": "B", "simple_family_id": "F1", "hybrid_score": 0.95},
        {"patent_id": "C", "simple_family_id": "F2", "hybrid_score": 0.90},
    ])

    out, _ = deduplicate_families(df, top_k=2)

    assert out["patent_id"].tolist() == ["A", "C"]
    assert out["family_id"].tolist() == ["F1", "F2"]


if __name__ == "__main__":
    test_highest_ranked_member_represents_family()
    test_unknown_families_are_not_collapsed()
    test_family_alias_is_normalized()
    print("All family dedup tests passed.")
