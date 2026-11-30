from claim_evidence_upgrade.report import render_claim_evidence_markdown
def test_report_language():
    md=render_claim_evidence_markdown("A sensor system.",[{
        "index":1,"limitation_text":"A sensor system.","similarity_score":0.81,
        "evidence_indicator":"Strong similarity-based evidence",
        "matching_passage":"A sensor system configured to detect a parameter.","source_field_label":"Claims"}],"Test patent")
    assert "Similarity-Based Evidence Indicators" in md
    assert "Matching source passage" in md
    assert "not legal conclusions" in md
