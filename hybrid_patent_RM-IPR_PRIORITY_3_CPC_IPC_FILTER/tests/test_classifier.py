
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from patent_classification_upgrade.classifier import (
    apply_classification_filter,
    parse_codes,
)


def test_parse_multiple_codes():
    assert parse_codes("G06F3/01, H04L12/00;G06F") == [
        "G06F3/01",
        "H04L12/00",
        "G06F",
    ]


def test_exact_match():
    df = pd.DataFrame([
        {"patent_id": "A", "cpc_class": "G06F3/01", "hybrid_score": 0.9},
        {"patent_id": "B", "cpc_class": "G06F3/02", "hybrid_score": 0.8},
    ])

    out, report = apply_classification_filter(
        df,
        ["G06F3/01"],
        classification_type="cpc",
        match_mode="exact",
        filter_mode="strict",
    )

    assert out["patent_id"].tolist() == ["A"]
    assert report["status"] == "matched"


def test_prefix_match():
    df = pd.DataFrame([
        {"patent_id": "A", "cpc_class": "G06F3/01", "hybrid_score": 0.9},
        {"patent_id": "B", "cpc_class": "G06F16/00", "hybrid_score": 0.8},
        {"patent_id": "C", "cpc_class": "H04L12/00", "hybrid_score": 0.7},
    ])

    out, _ = apply_classification_filter(
        df,
        ["G06F"],
        classification_type="cpc",
        match_mode="prefix",
        filter_mode="strict",
    )

    assert out["patent_id"].tolist() == ["A", "B"]


def test_boost_keeps_nonmatching_records():
    df = pd.DataFrame([
        {"patent_id": "A", "cpc_class": "G06F3/01", "hybrid_score": 0.80},
        {"patent_id": "B", "cpc_class": "H04L12/00", "hybrid_score": 0.90},
    ])

    out, report = apply_classification_filter(
        df,
        ["G06F"],
        classification_type="cpc",
        match_mode="prefix",
        filter_mode="boost",
        boost=0.20,
    )

    assert len(out) == 2
    assert out.iloc[0]["patent_id"] == "A"
    assert report["status"] == "boost_applied"


def test_no_match_is_reported():
    df = pd.DataFrame([
        {"patent_id": "A", "ipc_class": "H04L12/00", "hybrid_score": 0.8},
    ])

    out, report = apply_classification_filter(
        df,
        ["G06F"],
        classification_type="ipc",
        match_mode="prefix",
        filter_mode="strict",
    )

    assert out.empty
    assert report["status"] == "no_matches"
    assert report["match_count"] == 0


if __name__ == "__main__":
    test_parse_multiple_codes()
    test_exact_match()
    test_prefix_match()
    test_boost_keeps_nonmatching_records()
    test_no_match_is_reported()
    print("All classifier tests passed.")
