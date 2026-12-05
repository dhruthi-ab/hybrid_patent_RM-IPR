"""Downloadable Patent Prior-Art Analysis Report Generator.

Generates structured Markdown, HTML, and JSON reports containing:
- Invention query metadata & query understanding diagnostics
- Preliminary Prior-Art Collision-Risk Indicator & strict non-legal disclaimer
- Ranked prior-art patents with section-wise scores and explanations
- Claim-level element-to-passage evidence mapping tables & source citations
"""

import datetime
import html
import json
from typing import Dict, List


def generate_markdown_report(
    title: str,
    query_used: str,
    retrieval_config: Dict,
    novelty_analysis: Dict,
    explanations: List[Dict],
    elements: List[Dict],
    query_analysis: Dict = None,
) -> str:
    """Build a complete, publication-ready Markdown prior-art analysis report."""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"# Patent Prior-Art Retrieval & Evidence Analysis Report",
        f"**Generated:** {now_str}  ",
        f"**Invention Title:** {title or 'Untitled Disclosure'}  ",
        f"**Retrieval Mode:** `{retrieval_config.get('mode', 'hybrid_weighted')}` | "
        f"**Scope:** `{retrieval_config.get('retrieval_scope', 'whole_document')}` | "
        f"**Model:** `{retrieval_config.get('model_name', 'N/A')}`  ",
        "",
        "> **LEGAL NOTICE:** " + novelty_analysis.get(
            "disclaimer",
            "Preliminary algorithmic similarity indicator only. Does NOT constitute a legal determination of patent novelty or patentability.",
        ),
        "",
        "---",
        "## 1. Search Query & Configuration",
        f"**Executed Query:**  ",
        f"> {query_used}",
        "",
        f"- **Lexical Weight (alpha):** `{retrieval_config.get('lexical_weight', 0.5)}`",
        f"- **Execution Latency:** `{novelty_analysis.get('elapsed_ms', 'N/A')} ms`",
    ]
    if retrieval_config.get("section_weights"):
        sw = retrieval_config["section_weights"]
        lines.append(
            f"- **Section Weights:** Title=`{sw.get('title', 0):.2f}`, Abstract=`{sw.get('abstract', 0):.2f}`, "
            f"Description=`{sw.get('description', 0):.2f}`, Claims=`{sw.get('claims', 0):.2f}`"
        )

    if query_analysis:
        lines.extend([
            "",
            "### Query Understanding Summary",
            f"- **Query Specificity Score:** `{query_analysis.get('quality_score', 'N/A')}/100`",
        ])
        if query_analysis.get("vague_terms"):
            v_str = ", ".join(f"`{v['term']}`" for v in query_analysis["vague_terms"])
            lines.append(f"- **Flagged Vague Terms:** {v_str}")
        if query_analysis.get("missing_aspects"):
            lines.append("- **Identified Technical Gaps:**")
            for gap in query_analysis["missing_aspects"]:
                lines.append(f"  - {gap}")

    lines.extend([
        "",
        "---",
        "## 2. Preliminary Prior-Art Similarity Overview",
        f"- **Collision-Risk Indicator:** `{novelty_analysis.get('risk_score', 0.0)}%` — **{novelty_analysis.get('risk_label', 'N/A')}**",
        f"- **Summary:** {novelty_analysis.get('summary', '')}",
        f"- **Overlapping Technical Terms:** {', '.join(novelty_analysis.get('overlapping_keywords', [])) or 'None'}",
        f"- **Distinctive Query Terms:** {', '.join(novelty_analysis.get('distinctive_novel_keywords', [])) or 'None'}",
        "",
    ])

    if elements:
        lines.extend([
            "---",
            "## 3. Extracted Invention Technical Elements",
        ])
        for elem in elements:
            lines.append(f"- **{elem['element_id']}** ({elem['source']}): {elem['text']}")
        lines.append("")

    lines.extend([
        "---",
        "## 4. Ranked Prior-Art Patents & Claim-Level Evidence",
    ])

    for exp in explanations:
        lines.extend([
            f"### #{exp['rank']} [{exp['patent_id']}] {exp['title']}",
            f"- **CPC / IPC:** `{exp.get('cpc_class', 'N/A')}` | `{exp.get('ipc_section', 'N/A')}`",
            f"- **Assignee / Filing Date:** {exp.get('assignee', 'N/A')} | {exp.get('filing_date', 'N/A')}",
            f"- **Source Reference:** {exp.get('source_url', 'N/A') or 'Local Corpus Record'}",
            f"- **Scores:** Overall=`{exp['overall_score']:.4f}`, Lexical=`{exp['lexical_score']:.4f}`, "
            f"Semantic=`{exp['semantic_score']:.4f}`, Re-Rank=`{exp['rerank_score']:.4f}`",
        ])
        if exp.get("section_scores"):
            sec_parts = [f"{k.title()}=`{v:.4f}`" for k, v in exp["section_scores"].items()]
            lines.append(f"- **Section-Wise Scores:** {', '.join(sec_parts)}")

        lines.append(f"- **Matched Keywords:** {', '.join(exp['matched_keywords'][:12]) or 'None'}")
        lines.append("- **Retrieval Rationale:**")
        for r in exp.get("reasons", []):
            lines.append(f"  - {r}")

        if exp.get("claim_mappings"):
            lines.extend([
                "",
                "| Element | Source | Status | Evidence Type | Sem Sim | Direct Text | Identifier / Citation | Supporting Passage |",
                "| :--- | :--- | :---: | :--- | :---: | :---: | :--- | :--- |",
            ])
            for m in exp["claim_mappings"]:
                passage_clean = str(m.get("supporting_passage", "")).replace("\n", " ").replace("|", "/")
                if len(passage_clean) > 140:
                    passage_clean = passage_clean[:137] + "..."
                status_lbl = f"{m['status']} (Human)" if m.get("human_corrected") else m["status"]
                ident = m.get("citation_ref") or m.get("identifier") or m.get("section", "None")
                ev_type = m.get("evidence_type", "Algorithmic")
                dt_score = float(m.get("direct_textual_score", m.get("keyword_overlap", 0.0)))
                lines.append(
                    f"| {m['element_id']} | {m['element_source']} | **{status_lbl}** | {ev_type} | "
                    f"{m['semantic_similarity']:.3f} | {dt_score:.3f} | `{ident}` | {passage_clean} |"
                )
        lines.append("")

    return "\n".join(lines)


def generate_html_report(
    title: str,
    query_used: str,
    retrieval_config: Dict,
    novelty_analysis: Dict,
    explanations: List[Dict],
    elements: List[Dict],
    query_analysis: Dict = None,
) -> str:
    """Build a self-contained, styled HTML analysis report for offline viewing or printing."""
    esc = html.escape
    cards_html = []
    for exp in explanations:
        sec_str = " | ".join(f"{k.title()}: {v:.3f}" for k, v in exp.get("section_scores", {}).items())
        reasons_li = "".join(f"<li>{esc(r)}</li>" for r in exp.get("reasons", []))
        rows_html = []
        for m in exp.get("claim_mappings", []):
            color = "#10b981" if m["status"] == "Exact" else ("#f59e0b" if m["status"] == "Partial" else "#94a3b8")
            status_txt = f"{m['status']} (Human)" if m.get("human_corrected") else m["status"]
            ident = m.get("citation_ref") or m.get("identifier") or m.get("section", "")
            ev_type = m.get("evidence_type", "")
            rows_html.append(
                f"<tr><td>{esc(m['element_id'])}</td><td>{esc(m['element_text'])}</td>"
                f"<td style='color:{color};font-weight:700'>{esc(status_txt)}</td>"
                f"<td>{esc(ev_type)}</td><td>{m['semantic_similarity']:.3f}</td><td>{esc(ident)}</td>"
                f"<td>{esc(m['supporting_passage'])}</td></tr>"
            )
        table_html = (
            "<table><thead><tr><th>ID</th><th>Invention Element</th><th>Match</th><th>Evidence Type</th><th>Sim</th><th>Claim/Para ID</th><th>Supporting Passage</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table>"
            if rows_html else ""
        )
        src_link = (
            f"<a href='{esc(exp['source_url'])}' target='_blank'>{esc(exp['source_url'])}</a>"
            if exp.get("source_url") else "Local Dataset Record"
        )
        cards_html.append(f"""
        <div class="card">
            <h3>#{exp['rank']} [{esc(exp['patent_id'])}] {esc(exp['title'])}</h3>
            <p><strong>Overall:</strong> {exp['overall_score']:.4f} | <strong>Lexical:</strong> {exp['lexical_score']:.4f} |
               <strong>Semantic:</strong> {exp['semantic_score']:.4f} | <strong>CPC:</strong> {esc(exp.get('cpc_class',''))}</p>
            {f'<p><strong>Section Scores:</strong> {esc(sec_str)}</p>' if sec_str else ''}
            <p><strong>Source:</strong> {src_link}</p>
            <ul>{reasons_li}</ul>
            {table_html}
        </div>
        """)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Prior-Art Analysis Report - {esc(title or 'Invention')}</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 32px; color: #1e293b; line-height: 1.5; }}
.disclaimer {{ background: #fef3c7; border-left: 5px solid #d97706; padding: 12px 16px; margin-bottom: 20px; }}
.card {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 16px 20px; margin-bottom: 20px; }}
table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.9rem; }}
th, td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; vertical-align: top; }}
th {{ background: #f1f5f9; }}
</style>
</head>
<body>
<h1>Patent Prior-Art Retrieval &amp; Claim-Evidence Report</h1>
<p><strong>Invention:</strong> {esc(title or 'Untitled')} | <strong>Mode:</strong> {esc(str(retrieval_config.get('mode')))} |
<strong>Scope:</strong> {esc(str(retrieval_config.get('retrieval_scope')))}</p>
<div class="disclaimer"><strong>Legal Notice:</strong> {esc(novelty_analysis.get('disclaimer', ''))}</div>
<p><strong>Query Executed:</strong> {esc(query_used)}</p>
<p><strong>Preliminary Collision-Risk Indicator:</strong> {novelty_analysis.get('risk_score', 0.0)}% — {esc(novelty_analysis.get('risk_label', ''))}</p>
<hr/>
{''.join(cards_html)}
</body>
</html>"""


def generate_json_report(
    title: str,
    query_used: str,
    retrieval_config: Dict,
    novelty_analysis: Dict,
    explanations: List[Dict],
    elements: List[Dict],
    query_analysis: Dict = None,
) -> str:
    """Serialize full structured analysis report to JSON."""
    payload = {
        "generated_at": datetime.datetime.now().isoformat(),
        "invention_title": title,
        "query_used": query_used,
        "retrieval_config": retrieval_config,
        "query_analysis": query_analysis or {},
        "preliminary_similarity_indicator": novelty_analysis,
        "extracted_elements": elements,
        "retrieved_patents": explanations,
    }
    return json.dumps(payload, indent=2)
