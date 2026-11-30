import pandas as pd
from data_quality import validate_patent_csv

def test_validator_reports_unverified_dataset(tmp_path):
    path = tmp_path / "sample.csv"
    pd.DataFrame([{
        "patent_id": "SOURCE_ROW_1", "title": "", "abstract": "Example abstract",
        "source_url": "https://example.org/data"
    }]).to_csv(path, index=False)
    report = validate_patent_csv(path)
    assert report["rows"] == 1
    assert report["authenticity_established"] is False
    assert any("unverified" in warning.lower() for warning in report["warnings"])
