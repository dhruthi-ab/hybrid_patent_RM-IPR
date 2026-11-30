from __future__ import annotations
from typing import Any, Dict, Iterable, Optional
DISCLAIMER = "Similarity-based evidence indicators are research/retrieval aids only. They are not legal conclusions and do not establish anticipation, obviousness, novelty, inventive step, infringement, or patentability."
def render_claim_evidence_markdown(claim_text: str, evidence_rows: Iterable[Dict[str, Any]], source_title: Optional[str] = None) -> str:
    lines = ["## Claim Comparison — Similarity-Based Evidence Indicators", "", f"> **Important:** {DISCLAIMER}", "", f"**Subject claim:** {claim_text or 'Not provided'}", f"**Compared source patent:** {source_title or 'Top retrieved source'}", "", "| # | Claim element | Similarity | Evidence indicator | Matching source passage | Source field |", "|---:|---|---:|---|---|---|"]
    for row in evidence_rows:
        clause = str(row.get("limitation_text", "")).replace("|", "\\|")
        passage = str(row.get("matching_passage", "")).replace("|", "\\|")
        indicator = str(row.get("evidence_indicator", "")).replace("|", "\\|")
        field = str(row.get("source_field_label", row.get("source_field", ""))).replace("|", "\\|")
        score = row.get("similarity_score")
        score_text = "N/A" if score is None else f"{float(score):.3f}"
        lines.append(f"| {row.get('index', '')} | {clause} | `{score_text}` | **{indicator}** | {passage} | {field} |")
    lines += ["", f"**Interpretation:** {DISCLAIMER}", ""]
    return "\n".join(lines)
