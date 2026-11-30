from pathlib import Path
import sys
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from patent_upgrades.core import (
    normalize_patent_table,
    group_patent_families,
    deduplicate_by_family,
    filter_by_classification,
    temporal_prior_art_filter,
    build_citation_network,
    analyze_claim_coverage,
    build_evidence_provenance,
    explain_retrieval,
    calibrated_research_confidence,
    record_feedback,
    apply_feedback_rerank,
)

st.set_page_config(page_title="Patent Intelligence — Additive Upgrades", layout="wide")
st.title("⚖️ Patent Intelligence — Additive Upgrade Dashboard")
st.caption("This is a separate dashboard. Your existing app.py is not modified.")

default_candidates = [
    Path("data/uspto_patents_large.csv"),
    Path("data/patents_real_benchmark.csv"),
    Path("data/patents_demo.csv"),
]
existing = next((p for p in default_candidates if p.exists()), None)

uploaded = st.file_uploader("Upload a patent CSV", type=["csv"])
if uploaded is not None:
    df = pd.read_csv(uploaded).fillna("")
elif existing:
    df = pd.read_csv(existing).fillna("")
else:
    st.info("Upload a CSV. Minimum columns: patent_id, title, abstract.")
    st.stop()

try:
    df = normalize_patent_table(df)
except Exception as e:
    st.error(str(e))
    st.stop()

st.success(f"Loaded {len(df):,} records.")

tabs = st.tabs([
    "Family & Classification",
    "Temporal Prior Art",
    "Citation Network",
    "Claim Coverage",
    "Evidence & Explainability",
    "Human Feedback",
])

with tabs[0]:
    st.subheader("Patent family de-duplication")
    grouped, families = group_patent_families(df)
    st.write(f"Explicit multi-member families detected: **{len(families):,}**")
    if families:
        st.dataframe(grouped[grouped.family_member_count > 1][
            [c for c in ["patent_id", "family_id", "family_member_count", "title"] if c in grouped.columns]
        ].head(200), use_container_width=True)
    else:
        st.warning("No explicit family identifier was found. Family relationships are not inferred.")
    cpc = st.text_input("CPC prefixes (comma-separated)", placeholder="G06F, H04L")
    ipc = st.text_input("IPC prefixes (comma-separated)", placeholder="G06F, H04")
    filtered = filter_by_classification(
        df,
        [x.strip() for x in cpc.split(",") if x.strip()] or None,
        [x.strip() for x in ipc.split(",") if x.strip()] or None,
    )
    st.metric("Records after classification filter", len(filtered))
    st.dataframe(filtered.head(100), use_container_width=True)

with tabs[1]:
    st.subheader("Temporal prior-art research filter")
    cutoff = st.date_input("Relevant date / cutoff", value=pd.Timestamp.today().date())
    basis = st.selectbox("Date basis", ["publication", "priority", "filing"])
    temporal = temporal_prior_art_filter(df, cutoff, basis)
    a, b, c = st.columns(3)
    a.metric("Earlier / same cutoff", len(temporal["earlier"]))
    b.metric("Later", len(temporal["later"]))
    c.metric("Unknown date", len(temporal["unknown_date"]))
    st.info("This classification is a date filter for research. It is not a legal conclusion that a document qualifies as prior art.")
    st.dataframe(temporal["records"].head(200), use_container_width=True)

with tabs[2]:
    st.subheader("Citation network")
    seed = st.text_input("Optional seed patent IDs", placeholder="US123..., US456...")
    seeds = [x.strip() for x in seed.split(",") if x.strip()]
    network = build_citation_network(df, seeds or None)
    if not network["metadata_available"]:
        st.warning("No explicit citation metadata was found in this dataset, so a verified citation network cannot be built.")
    else:
        edges = network["edges"]
        st.metric("Citation edges", len(edges))
        st.dataframe(edges.head(500), use_container_width=True)
        nodes = network["nodes"]
        fig = go.Figure()
        # Simple deterministic radial layout for a lightweight visualization.
        import math
        pos = {}
        n = max(1, len(nodes))
        for i, node in enumerate(nodes):
            angle = 2 * math.pi * i / n
            pos[node] = (math.cos(angle), math.sin(angle))
        for _, e in edges.iterrows():
            x0, y0 = pos[e.source]; x1, y1 = pos[e.target]
            fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines",
                                     line=dict(width=1), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes],
            mode="markers+text", text=nodes, textposition="top center",
            marker=dict(size=10), hovertext=nodes, showlegend=False
        ))
        fig.update_layout(height=650, xaxis_visible=False, yaxis_visible=False)
        st.plotly_chart(fig, use_container_width=True)

with tabs[3]:
    st.subheader("Multi-patent claim coverage")
    claims = st.text_area("Independent claim / claim text", height=180)
    top_n = st.slider("Number of references to compare", 2, min(20, max(2, len(df))), min(10, max(2, len(df))))
    refs = df.head(top_n)
    if st.button("Analyze claim coverage"):
        result = analyze_claim_coverage(claims, refs)
        if result["single_reference"].empty:
            st.warning("Enter a claim with identifiable technical limitations.")
        else:
            st.markdown("### Single-reference mapping")
            st.dataframe(result["single_reference"], use_container_width=True)
            st.markdown("### Multi-reference research mapping")
            st.dataframe(result["multi_reference"], use_container_width=True)
            st.info(result["note"])

with tabs[4]:
    st.subheader("Evidence provenance & retrieval explainability")
    q = st.text_area("Research query", height=100)
    if q:
        # If this dashboard is given a result table exported from the original app,
        # upload it here; otherwise the first records are used only as a demonstration.
        st.caption("For exact ranking explanations, upload/export the original search results with score columns.")
    result_file = st.file_uploader("Optional search-results CSV", type=["csv"], key="results")
    results = pd.read_csv(result_file).fillna("") if result_file else df.head(20).copy()
    prov = build_evidence_provenance(results, q)
    expl = explain_retrieval(results, q)
    conf = calibrated_research_confidence(results, prov)
    st.markdown("### Provenance")
    st.dataframe(prov, use_container_width=True)
    st.markdown("### Why ranked highly")
    st.dataframe(expl, use_container_width=True)
    st.markdown("### Research confidence")
    st.dataframe(conf, use_container_width=True)

with tabs[5]:
    st.subheader("Human relevance feedback")
    feedback_path = ROOT / "patent_upgrades" / "feedback.csv"
    q = st.text_input("Query used for review")
    pid = st.text_input("Patent ID")
    label = st.selectbox("Label", ["relevant", "irrelevant", "uncertain"])
    note = st.text_input("Reviewer note")
    if st.button("Save feedback"):
        if not pid.strip():
            st.error("Enter a patent ID.")
        else:
            record_feedback(feedback_path, pid, label, q, note)
            st.success("Feedback saved.")
    if feedback_path.exists():
        fb = pd.read_csv(feedback_path).fillna("")
        st.dataframe(fb.tail(200), use_container_width=True)
        if q:
            adjusted = apply_feedback_rerank(df.head(50), feedback_path, q)
            if "feedback_adjusted_score" in adjusted:
                st.markdown("### Feedback-adjusted ranking")
                st.dataframe(adjusted.head(50), use_container_width=True)
