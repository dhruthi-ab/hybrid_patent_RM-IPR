"""Hybrid AI Patent Prior-Art Retrieval & Research Intelligence Platform.

Features:
- Section-Aware Patent Retrieval (Title, Abstract, Description, Claims with configurable weights)
- Intelligent Query Understanding (vague/missing diagnostics, terminology suggestions, editable refined query)
- Advanced Hybrid Retrieval (BM25, SBERT, Configurable Convex Combination & RRF, Cross-Encoder Re-Ranking)
- Claim-Level Evidence Mapping (Exact / Partial / Missing element analysis with supporting passages & citations)
- Explainable Search Results (scores, keywords, section breakdown, claim alignment, retrieval rationale)
- 2D Semantic Patent Landscape Visualizer (PCA + Plotly)
- Research Benchmark & Cross-Domain Evaluation Studio (P@5/10, Recall@10/50, MAP, MRR, nDCG, Latency, Wilcoxon)
- Downloadable Prior-Art Analysis Reports (Markdown, HTML, JSON)
- Model Fine-Tuning Studio & Dataset Explorer
"""

import glob
import json
import os
import time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from annotation_workflow import (
    DEFAULT_EXPERT_REVIEWS_PATH,
    build_annotated_export_payload,
    save_expert_patent_review,
)
from claim_mapper import (
    ClaimConfidenceCalibrator,
    DEFAULT_CLAIM_CORRECTIONS_PATH,
    LEGAL_DISCLAIMER,
    VALID_CLAIM_LABELS,
    apply_human_corrections_to_mappings,
    build_patent_explanations,
    evaluate_claim_mapping_pipeline,
    extract_invention_elements,
    save_claim_match_correction,
)
from download_uspto import audit_dataset_quality, download_and_format, validate_patent_dataset
from evaluator import (
    PRECISION_K_CONVENTION_NOTE,
    benchmark_cross_encoder_optimization,
    compare_embedding_models_identically,
    evaluate_cross_domain,
    evaluate_engine_benchmarks,
    evaluate_real_benchmark,
    evaluate_temporal_prior_art,
    run_comprehensive_research_suite,
)
from query_analyzer import analyze_invention_query
from real_benchmark import (
    RELEVANCE_GRADE_LABELS,
    compute_inter_annotator_kappa,
    save_human_qrel_judgment,
    verify_human_qrels_integrity,
)
from report_generator import (
    generate_html_report,
    generate_json_report,
    generate_markdown_report,
)
from search_engine import (
    DEFAULT_SECTION_WEIGHTS,
    HybridPatentSearch,
    resolve_patent_data_path,
    resolve_patent_source_files,
)
from trainer import PatentModelTrainer

# Configure Page
st.set_page_config(
    page_title="Hybrid Patent AI | Prior-Art Intelligence",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling for an Executive, Research-Oriented Dashboard
st.markdown("""
<style>
    .reportview-container {
        background: #0f172a;
    }
    .metric-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.8) 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 18px 22px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
    }
    .patent-card {
        background: #1e293b;
        border-radius: 10px;
        border-left: 5px solid #3b82f6;
        padding: 18px 24px;
        margin-bottom: 16px;
        border-top: 1px solid rgba(255, 255, 255, 0.05);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    }
    .keyword-badge-pos {
        display: inline-block;
        background-color: rgba(239, 68, 68, 0.15);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.3);
        border-radius: 6px;
        padding: 2px 8px;
        margin: 2px;
        font-size: 0.82rem;
    }
    .keyword-badge-novel {
        display: inline-block;
        background-color: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 6px;
        padding: 2px 8px;
        margin: 2px;
        font-size: 0.82rem;
    }
    .keyword-badge-term {
        display: inline-block;
        background-color: rgba(59, 130, 246, 0.15);
        color: #60a5fa;
        border: 1px solid rgba(59, 130, 246, 0.3);
        border-radius: 6px;
        padding: 2px 8px;
        margin: 2px;
        font-size: 0.82rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        font-weight: 600;
        border-radius: 8px 8px 0 0;
    }
</style>
""", unsafe_allow_html=True)


# Preset Inventions for Instant Demo Testing
PRESET_INVENTIONS = {
    "Select a pre-configured invention...": {
        "title": "",
        "abstract": "",
        "description": "",
        "claims": "",
        "category": "All Domains",
    },
    "AI: Sparse Multi-Head Attention Transformer": {
        "title": "Dynamic Routing Sparse Transformer for Long Sequence Attention",
        "abstract": "A neural sequence model partitions query-key attention into factorized memory blocks using dynamic gating. Memory complexity scales linearly O(N) rather than quadratically O(N^2) while retaining cross-context representations.",
        "description": "Input token embeddings are projected into query, key, and value tensors across parallel hardware accelerators. A learned routing gate assigns each query token to a bounded subset of factorized key-value memory blocks, avoiding dense quadratic matrix products.",
        "claims": "1. An attention processor computing factorized token projections; a gating routing module routing query tokens to sparse memory blocks; and a context synthesizer outputting transformed sequence representations.",
        "category": "G - Physics & Computing",
    },
    "Energy: Solid-State Lithium Battery with Silicon Anode": {
        "title": "Solid-State Lithium Battery with Sulfide Ceramic Electrolyte",
        "abstract": "A high-energy-density rechargeable electrochemical cell combines a lithium phosphorus sulfide solid electrolyte with a silicon nanowire anode and an elastic polymer buffer to suppress lithium dendrite formation.",
        "description": "During high-rate charging, silicon nanowires expand radially while a crosslinked fluoroelastomer buffer layer positioned at the electrolyte-anode interface absorbs mechanical strain and prevents dendrite penetration.",
        "claims": "1. An electrochemical battery comprising: an anode comprising silicon nanowires; a sulfide solid-state ceramic electrolyte layer; and an elastic fluoroelastomer interfacial buffer suppressing mechanical stress.",
        "category": "H - Electricity",
    },
    "Robotics: Autonomous Vehicle LiDAR-Radar-Camera Fusion": {
        "title": "Multi-Modal Bird's-Eye-View Sensor Fusion for Autonomous Navigation",
        "abstract": "An autonomous driving perception system integrates 3D point clouds from solid-state LiDAR, Doppler velocity radar, and multi-camera RGB feeds into a unified bird's-eye-view temporal feature map.",
        "description": "Spatial calibration transforms point clouds and radar reflections into a common ego-vehicle coordinate frame, where cross-attention transformer layers align multi-camera image semantics with depth measurements.",
        "claims": "1. A vehicle perception unit comprising: a solid-state LiDAR array; radar sensors; cameras; and a deep neural cross-attention network fusing spatial sensor streams into bird's-eye-view trajectory predictions.",
        "category": "B - Transporting & Operations",
    },
    "MedTech: Non-Invasive Optical Raman Glucose Monitor": {
        "title": "Wearable Raman Spectroscopy Sensor for Transcutaneous Glucose Detection",
        "abstract": "A non-invasive continuous glucose monitor projects multi-wavelength near-infrared laser pulses into epidermal tissue, measuring backscattered Raman emission spectra with machine learning noise filtering.",
        "description": "An optical spectrometer collects shifted Raman wavelengths from interstitial capillary beds while a regression filter separates glucose spectral peaks from skin collagen and water background fluorescence.",
        "claims": "1. A diagnostic device comprising: a multi-wavelength laser diode; an optical spectrometer collecting backscattered Raman spectra from capillary beds; and a regression model isolating blood glucose peaks.",
        "category": "A - Human Necessities",
    },
    "IoT: Smart Hydration Bottle with Capacitive Level Sensor": {
        "title": "Connected Drinking Vessel with Automated Hydration Telemetry",
        "abstract": "A smart insulated water bottle measures real-time fluid consumption using longitudinal capacitive sensing strips and transmits scheduled hydration alerts to a connected smartphone application.",
        "description": "Longitudinal capacitive electrodes embedded in the inner vessel wall detect dielectric shifts proportional to fluid height, while a low-energy Bluetooth microcontroller logs intake events.",
        "claims": "1. A hydration tracking container comprising: an insulated fluid reservoir; capacitive strip sensors detecting liquid volume levels; a Bluetooth transceiver; and a microcontroller calculating daily hydration targets.",
        "category": "A - Human Necessities",
    },
}


# Sidebar Configuration
st.sidebar.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=64)
st.sidebar.title("Hybrid Patent AI")
st.sidebar.caption("Research-Grade Prior-Art & Claim Evidence Platform")

# 1. Dataset Selection (Strictly Separating Real Patent Corpora from Synthetic Demo Data)
st.sidebar.subheader("📂 Document Corpus")
corpus_options = {
    "[SYNTHETIC DEMO ONLY] Benchmark (350 Records, 25 Families)": "data/patents_real_benchmark.csv",
    "[REAL / VERIFIED] USPTO HUPD Corpus (5,200 Unique Records)": "data/patents_verified_hupd_5k.csv",
    "[REAL / ABSTRACTS] Authentic CCDV Corpus (1,000 Abstracts)": "data/patents_authentic_ccdv.csv",
    "[REAL] USPTO Fetched Corpus (uspto_patents_large.csv)": "data/uspto_patents_large.csv",
    "[SYNTHETIC DEMO ONLY] Legacy Demo Dataset (20 Records)": "data/patents_demo.csv",
}
for custom_csv in sorted(glob.glob("data/custom_*.csv")):
    corpus_options[f"Custom: {os.path.basename(custom_csv)}"] = custom_csv

finetuned_path = "models/patent_hybrid_finetuned"
has_finetuned = os.path.exists(finetuned_path) and os.path.exists(os.path.join(finetuned_path, "model.safetensors"))
holdout_path = "models/patent_domain_holdout"
has_holdout = os.path.exists(holdout_path) and os.path.exists(os.path.join(holdout_path, "model.safetensors"))

corpus_choice = st.sidebar.selectbox("Active Patent Corpus", list(corpus_options.keys()))
csv_path = corpus_options[corpus_choice]

if not resolve_patent_source_files(csv_path):
    if "uspto_patents_large" in csv_path:
        with st.sidebar.status("Downloading USPTO patent dataset..."):
            download_and_format(1000, csv_path)
    elif "patents_verified_hupd_5k" in csv_path:
        st.sidebar.warning("HUPD 5K corpus not found on disk; falling back to Authentic CCDV if available.")
        csv_path = "data/patents_authentic_ccdv.csv" if os.path.exists("data/patents_authentic_ccdv.csv") else "data/patents_demo.csv"
    else:
        csv_path = "data/patents_demo.csv"

# 2. Embedding Model Selection
st.sidebar.subheader("🧠 Semantic Neural Model")
model_options = {
    "MiniLM-L6-v2 (General SBERT, Default)": "sentence-transformers/all-MiniLM-L6-v2",
    "PatentSBERTa (Domain-Adapted HF)": "AI-Growth-Lab/PatentSBERTa",
}
if has_finetuned:
    model_options["🎯 Fine-Tuned Patent Model (Local)"] = finetuned_path
if has_holdout:
    model_options["🧪 Domain-Holdout Patent Model (Local)"] = holdout_path

model_choice = st.sidebar.selectbox("Embedding Model", list(model_options.keys()))
model_name = model_options[model_choice]

# 3. Retrieval Pipeline Mode & Scope
st.sidebar.subheader("⚙️ Retrieval Architecture")
retrieval_mode = st.sidebar.selectbox(
    "Scoring & Fusion Pipeline",
    [
        ("Hybrid Convex Combination", "hybrid_weighted"),
        ("Two-Stage Cross-Encoder (after Convex)", "neural_rerank"),
        ("Reciprocal Rank Fusion (RRF)", "hybrid_rrf"),
        ("Two-Stage Cross-Encoder (after RRF)", "rrf_rerank"),
        ("Pure Semantic Dense Search", "semantic_only"),
        ("Pure Lexical BM25 Search", "lexical_only"),
    ],
    format_func=lambda x: x[0],
)[1]

retrieval_scope_label = st.sidebar.radio(
    "Document Indexing Scope",
    ["Section-Aware (Title/Abstract/Desc/Claims)", "Whole-Document"],
    index=0,
)
retrieval_scope = "section_aware" if retrieval_scope_label.startswith("Section-Aware") else "whole_document"

lexical_weight = 0.4
rrf_k = 60
rrf_lexical_weight = 0.5
if retrieval_mode in ["hybrid_weighted", "neural_rerank"]:
    lexical_weight = st.sidebar.slider(
        "Convex Lexical Weight (α)",
        min_value=0.0,
        max_value=1.0,
        value=0.4,
        step=0.05,
        help="α weights BM25 lexical overlap. (1 - α) weights dense semantic similarity.",
    )
elif retrieval_mode in ["hybrid_rrf", "rrf_rerank"]:
    rrf_k = st.sidebar.slider("RRF Rank Constant (k)", min_value=10, max_value=100, value=60, step=5)
    rrf_lexical_weight = st.sidebar.slider(
        "RRF Lexical Weight",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
    )

section_weights = dict(DEFAULT_SECTION_WEIGHTS)
if retrieval_scope == "section_aware":
    with st.sidebar.expander("⚖️ Section Weights (Auto-Normalized)", expanded=False):
        w_title = st.slider("Title Weight", 0.0, 1.0, float(DEFAULT_SECTION_WEIGHTS["title"]), 0.05)
        w_abs = st.slider("Abstract Weight", 0.0, 1.0, float(DEFAULT_SECTION_WEIGHTS["abstract"]), 0.05)
        w_desc = st.slider("Description Weight", 0.0, 1.0, float(DEFAULT_SECTION_WEIGHTS["description"]), 0.05)
        w_clm = st.slider("Claims Weight", 0.0, 1.0, float(DEFAULT_SECTION_WEIGHTS["claims"]), 0.05)
        if (w_title + w_abs + w_desc + w_clm) > 0:
            section_weights = {
                "title": w_title,
                "abstract": w_abs,
                "description": w_desc,
                "claims": w_clm,
            }
        else:
            st.warning("At least one section weight must be > 0; reverting to defaults.")

top_k = st.sidebar.slider("Number of Top Documents", min_value=1, max_value=25, value=5)
rerank_strategy = "adaptive_margin"
top_candidates_for_rerank = 12
rerank_batch_size = 32
rerank_max_length = 256
if retrieval_mode in ("neural_rerank", "rrf_rerank"):
    with st.sidebar.expander("⚡ Cross-Encoder Optimization", expanded=False):
        rerank_strategy = st.radio(
            "Candidate Selection Strategy",
            ["adaptive_margin", "fixed_top_k"],
            index=0,
            help="adaptive_margin prunes low-scoring Stage-1 tail candidates before transformer inference.",
        )
        top_candidates_for_rerank = st.slider("Max Re-Rank Candidates (M)", min_value=5, max_value=30, value=12)
        rerank_batch_size = st.select_slider("Batch Size", options=[4, 8, 16, 32], value=32)
        rerank_max_length = st.select_slider("Max Token Budget", options=[128, 256, 384, 512], value=256)

deduplicate_families = st.sidebar.checkbox(
    "Deduplicate Patent Families",
    value=True,
    help="Cap sibling/continuation records sharing the same family_id after reranking so top-K shows distinct patent families.",
)
max_per_family = 1
if deduplicate_families:
    max_per_family = st.sidebar.slider("Max Results per Family", min_value=1, max_value=5, value=1)


@st.cache_resource(show_spinner=False)
def load_engine(path: str, m_name: str):
    return HybridPatentSearch(csv_path=path, model_name=m_name)


with st.spinner("Initializing Hybrid Patent Index (Whole-Doc + Section-Aware BM25 & Embeddings)..."):
    try:
        search_engine = load_engine(csv_path, model_name)
    except Exception as exc:
        st.error(f"Error loading search engine for `{model_name}`: {exc}")
        st.info("Tip: Switch to `MiniLM-L6-v2 (General SBERT, Default)` or `Fine-Tuned Patent Model (Local)` if running offline.")
        st.stop()

# Sidebar Corpus Stats & Provenance
prov_summary = search_engine.get_corpus_provenance_summary()
st.sidebar.markdown("---")
st.sidebar.markdown(
    f"**Corpus Size:** `{len(search_engine.patents):,}` rows "
    f"(`{prov_summary['unique_records']:,}` unique records, "
    f"`{prov_summary['unique_verified_families']:,}` verified families)"
)
st.sidebar.markdown(f"**Embedding Dim:** `{search_engine.embeddings.shape[1]}` dimensions")
st.sidebar.markdown(
    f"**Vector Index:** `{prov_summary.get('vector_index_backend', 'exact_numpy')}` "
    f"(`{prov_summary.get('vector_index_clusters', 1)}` clusters)"
)
active_secs = [s.title() for s, active in search_engine.active_sections.items() if active]
st.sidebar.markdown(f"**Active Sections:** `{', '.join(active_secs)}`")
if prov_summary.get("mixed_synthetic_and_real"):
    st.sidebar.error("MIXED CORPUS WARNING: Contains both synthetic and real records!")
elif prov_summary["synthetic_records"] > 0:
    st.sidebar.warning(f"Synthetic Demo Corpus ({prov_summary['synthetic_records']} synthetic records)")
elif prov_summary["verified_metadata_records"] > 0:
    st.sidebar.success(f"Verified Real Metadata ({prov_summary['verified_metadata_records']} real records)")
else:
    st.sidebar.info("Real Abstracts / Partial Metadata Corpus (0 synthetic)")

# Header Section
col_header, col_status = st.columns([3, 1])
with col_header:
    st.title("⚖️ Hybrid AI Patent Retrieval & Research Platform")
    st.markdown(
        "Section-Aware Prior-Art Search combining **Okapi BM25**, **Dense Semantic Encoders**, "
        "**Claim-Level Evidence Mapping**, **Query Understanding**, and **Cross-Domain Evaluation**."
    )
with col_status:
    st.markdown(f"""
    <div style='background: rgba(16, 185, 129, 0.1); border: 1px solid #10b981; border-radius: 8px; padding: 12px; text-align: center;'>
        <span style='color: #10b981; font-weight: 700; font-size: 1.1rem;'>● Online</span><br/>
        <span style='font-size: 0.85rem; color: #94a3b8;'>{retrieval_scope.replace('_', ' ').title()} Mode</span>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")


tabs = st.tabs([
    "🔎 Prior-Art Search & Evidence",
    "🌐 2D Semantic Patent Map",
    "📊 Benchmark & Research Studio",
    "🚀 Model Fine-Tuning Studio",
    "📁 Dataset Explorer & Ingestion",
    "🧑‍⚖️ Expert Review & Export",
])


# ==============================================================================
# TAB 1: PRIOR-ART SEARCH, QUERY UNDERSTANDING & CLAIM EVIDENCE MAPPING
# ==============================================================================
with tabs[0]:
    st.subheader("1. Describe Your Technical Invention")

    preset_selection = st.selectbox(
        "Load a sample patent disclosure:",
        list(PRESET_INVENTIONS.keys()),
    )
    selected_preset = PRESET_INVENTIONS[preset_selection]
    if st.session_state.get("_last_preset_selection") != preset_selection:
        st.session_state["_last_preset_selection"] = preset_selection
        st.session_state["inv_title_input"] = selected_preset["title"]
        st.session_state["inv_abstract_input"] = selected_preset["abstract"]
        st.session_state["inv_description_input"] = selected_preset.get("description", "")
        st.session_state["inv_claims_input"] = selected_preset["claims"]
        st.session_state.pop("query_analysis", None)
        st.session_state.pop("editable_refined_query", None)

    col_t1, col_t2, col_t3 = st.columns([2.2, 1.0, 1.0])
    with col_t1:
        title_input = st.text_input(
            "Invention Title",
            value=selected_preset["title"],
            placeholder="e.g. Dynamic Routing Sparse Transformer for Long Sequence Attention",
            key="inv_title_input",
        )
    with col_t2:
        domain_filter = st.selectbox(
            "IPC Section Filter",
            [
                "All Domains",
                "G - Physics & Computing",
                "H - Electricity",
                "A - Human Necessities",
                "B - Transporting & Operations",
                "C - Chemistry & Metallurgy",
                "F - Mechanical Engineering",
                "D - Textiles & Paper",
                "E - Fixed Constructions",
                "Y - Emerging Cross-Sectional Technologies",
            ],
            index=0,
        )
    with col_t3:
        cpc_filter_input = st.text_input(
            "CPC Prefix Filter (Optional)",
            value="",
            placeholder="e.g. G06N, H01M",
            help="Hierarchical CPC match (Section/Class/Subclass/Group, comma-separated). Returns 0 results if unmatched.",
            key="cpc_filter_input",
        )

    with st.expander("🏷️ CPC/IPC Match Mode & Optional Ranking Boost", expanded=False):
        c_col1, c_col2, c_col3 = st.columns([1.1, 1.5, 1.2])
        with c_col1:
            cpc_match_mode = st.radio(
                "CPC Filter Match Mode:",
                ["hierarchical", "exact"],
                horizontal=True,
                help="Hierarchical: G06N matches G06N 3/08. Exact: normalized full code match only.",
            )
        with c_col2:
            cpc_boost_codes_input = st.text_input(
                "Boost Target CPC/IPC Codes (Optional)",
                value="",
                placeholder="e.g. G06N 3/08, H01M",
                help="Optional soft ranking boost for patents matching these CPC/IPC codes.",
            )
        with c_col3:
            cpc_boost_weight = st.slider(
                "CPC Boost Weight",
                min_value=0.0,
                max_value=0.30,
                value=0.0,
                step=0.05,
                help="Adds weighted hierarchical CPC/IPC bonus onto fusion score when boost codes are specified.",
            )

    with st.expander("🗓️ Retrieval Date Window vs Legal Prior-Art Eligibility", expanded=False):
        st.caption(
            "Retrieval Date Window scopes results by date without making a legal eligibility claim. "
            "Legal Prior-Art Eligibility distinguishes §102(a)(1) (published before priority) from §102(a)(2) (earlier filing)."
        )
        tcol1, tcol2, tcol3 = st.columns([1.0, 1.0, 1.2])
        with tcol1:
            retrieval_date_from_input = st.text_input(
                "Retrieval Window From (YYYY-MM-DD)",
                value="",
                placeholder="e.g. 2018-01-01",
                key="retrieval_date_from_input",
            )
        with tcol2:
            retrieval_date_to_input = st.text_input(
                "Retrieval Window To (YYYY-MM-DD)",
                value="",
                placeholder="e.g. 2023-12-31",
                key="retrieval_date_to_input",
            )
        with tcol3:
            date_basis_choice = st.selectbox(
                "Retrieval Window Date Field",
                [
                    ("Verified Priority Date Only", "priority_only"),
                    ("Priority or Filing Date", "priority_or_filing"),
                    ("Publication Date", "publication"),
                    ("Earliest Verified Date", "earliest_verified"),
                ],
                format_func=lambda x: x[0],
            )[1]

        lcol1, lcol2, lcol3 = st.columns([1.0, 1.4, 1.0])
        with lcol1:
            target_priority_date_input = st.text_input(
                "Target Invention Priority Date (YYYY-MM-DD)",
                value="",
                placeholder="e.g. 2022-06-01",
                help="Assesses legal prior-art temporal eligibility relative to your invention's priority date.",
                key="target_priority_date_input",
            )
        with lcol2:
            eligibility_mode_choice = st.selectbox(
                "Legal Prior-Art Eligibility Rule",
                [
                    ("Retrieval Window Only (No Legal Cutoff)", "retrieval_window_only"),
                    ("Published Before Priority (§102(a)(1) / Art. 54(2))", "published_before_priority"),
                    ("Earlier Filing or Published (§102(a)(1)+(a)(2))", "earlier_filing_or_published"),
                ],
                format_func=lambda x: x[0],
            )[1]
        with lcol3:
            include_undated_chk = st.checkbox(
                "Include undated records",
                value=False,
                help="Keep unchecked for strict temporal correctness so undated records are excluded rather than assumed older.",
            )

    col_d1, col_d2, col_d3 = st.columns(3)
    with col_d1:
        desc_abstract = st.text_area(
            "Technical Abstract",
            value=selected_preset["abstract"],
            placeholder="Summarize technical problem, architecture, and key advantages...",
            height=135,
            key="inv_abstract_input",
        )
    with col_d2:
        desc_detail = st.text_area(
            "Detailed Technical Description (Optional)",
            value=selected_preset.get("description", ""),
            placeholder="Describe subsystems, materials, operational steps, thresholds, or chemical formulations...",
            height=135,
            key="inv_description_input",
        )
    with col_d3:
        claims_input = st.text_area(
            "Key Independent Claim(s) (Optional)",
            value=selected_preset["claims"],
            placeholder="1. A system comprising: a first module configured to...",
            height=135,
            key="inv_claims_input",
        )

    col_btn1, col_btn2 = st.columns([1, 1])
    with col_btn1:
        analyze_clicked = st.button("🧠 Analyze Query & Suggest Refinements", use_container_width=True)
    with col_btn2:
        search_clicked = st.button("🔍 Search Prior Art & Map Claims", type="primary", use_container_width=True)

    if analyze_clicked:
        if not (title_input.strip() or desc_abstract.strip() or desc_detail.strip() or claims_input.strip()):
            st.warning("Please enter at least a title or technical description before analyzing.")
        else:
            with st.spinner("Analyzing technical specificity and corpus terminology..."):
                qa_res = analyze_invention_query(
                    title=title_input,
                    abstract=desc_abstract,
                    description=desc_detail,
                    claims=claims_input,
                    search_engine=search_engine,
                )
                st.session_state["query_analysis"] = qa_res
                st.session_state["editable_refined_query"] = qa_res["suggested_query"]

    query_to_execute = ""
    using_refined_query = False
    raw_full_query = ". ".join(
        [p.strip() for p in (title_input, desc_abstract, desc_detail) if p and p.strip()]
    )
    if claims_input.strip():
        raw_full_query = f"{raw_full_query}. Claims: {claims_input.strip()}" if raw_full_query else claims_input.strip()

    # Interactive Query Understanding Panel (Accept or Edit Before Searching)
    if "query_analysis" in st.session_state and st.session_state["query_analysis"].get("original_query"):
        qa = st.session_state["query_analysis"]
        with st.expander("🧠 Intelligent Query Understanding & Terminology Refinement", expanded=True):
            qcol1, qcol2, qcol3 = st.columns([1, 2, 2])
            with qcol1:
                st.metric("Query Specificity", f"{qa['quality_score']}/100", f"{qa['token_count']} tech terms")
            with qcol2:
                st.markdown("**Vague / Non-Specific Terms:**")
                if qa["vague_terms"]:
                    for v in qa["vague_terms"]:
                        st.markdown(f"- `{v['term']}`: {v['recommendation']}")
                else:
                    st.success("No vague marketing buzzwords detected.")
            with qcol3:
                st.markdown("**Missing Technical Dimensions:**")
                if qa["missing_aspects"]:
                    for m in qa["missing_aspects"]:
                        st.markdown(f"- {m}")
                else:
                    st.success("Strong structural, operational, and parameter coverage.")

            if qa["alternative_terms"]:
                st.markdown("**Suggested Alternative Patent Terminology:**")
                for alt_grp in qa["alternative_terms"]:
                    badges = "".join(
                        f"<span class='keyword-badge-term'>{t}</span>" for t in alt_grp["alternatives"]
                    )
                    st.markdown(
                        f"*{alt_grp['source_term']}* ({alt_grp['origin']}): {badges}",
                        unsafe_allow_html=True,
                    )

            edited_query = st.text_area(
                "Suggested Improved Query (Edit freely before searching):",
                key="editable_refined_query",
                height=85,
            )
            query_mode_choice = st.radio(
                "Query to Execute:",
                ["Use Suggested / Edited Query", "Use Original Disclosure Query"],
                horizontal=True,
            )
            if query_mode_choice == "Use Suggested / Edited Query" and edited_query.strip():
                query_to_execute = edited_query.strip()
                using_refined_query = True
            else:
                query_to_execute = raw_full_query
    else:
        query_to_execute = raw_full_query

    use_claim_calibration = st.checkbox(
        "Enable Claim-Match Confidence Calibration (fits logistic calibrator on starter/labeled claim-match examples)",
        value=False,
        help="Optional Platt scaling over semantic similarity and keyword overlap using data/claim_match_eval_template.json.",
    )

    if search_clicked or (title_input.strip() and "last_search_results" not in st.session_state and not analyze_clicked):
        if not query_to_execute.strip():
            st.warning("Please provide at least an invention title or description to search.")
        else:
            expansion_suffix = ""
            if using_refined_query:
                exp_terms = (st.session_state.get("query_analysis") or {}).get("expansion_terms", [])
                if exp_terms:
                    expansion_suffix = f" {' '.join(exp_terms)}"
            section_queries_payload = {
                "title": (f"{title_input.strip()}{expansion_suffix}" if title_input.strip() else query_to_execute),
                "abstract": (query_to_execute if using_refined_query else (desc_abstract.strip() or query_to_execute)),
                "description": (f"{desc_detail.strip()}{expansion_suffix}" if desc_detail.strip() else (query_to_execute if using_refined_query else (desc_abstract.strip() or query_to_execute))),
                "claims": (f"{claims_input.strip()}{expansion_suffix}" if claims_input.strip() else query_to_execute),
            }
            calibrator_obj = None
            cal_metrics_info = None
            if use_claim_calibration and os.path.exists("data/claim_match_eval_template.json"):
                try:
                    with open("data/claim_match_eval_template.json", "r", encoding="utf-8") as cf:
                        cal_examples = json.load(cf).get("examples", [])
                    if len(cal_examples) >= 6:
                        calibrator_obj = ClaimConfidenceCalibrator()
                        cal_metrics_info = calibrator_obj.fit(cal_examples)
                except Exception:
                    calibrator_obj = None
                    cal_metrics_info = None
            with st.spinner("Executing hybrid retrieval, section scoring, and claim-level evidence mapping..."):
                try:
                    results_df, novelty = search_engine.search(
                        query=query_to_execute,
                        top_k=top_k,
                        lexical_weight=lexical_weight,
                        mode=retrieval_mode,
                        ipc_filter=domain_filter if domain_filter != "All Domains" else None,
                        cpc_filter=cpc_filter_input.strip() or None,
                        cpc_match_mode=cpc_match_mode,
                        cpc_boost_codes=cpc_boost_codes_input.strip() or None,
                        cpc_boost_weight=cpc_boost_weight,
                        date_basis=date_basis_choice,
                        include_undated=include_undated_chk,
                        retrieval_date_from=retrieval_date_from_input.strip() or None,
                        retrieval_date_to=retrieval_date_to_input.strip() or None,
                        target_priority_date=target_priority_date_input.strip() or None,
                        eligibility_mode=eligibility_mode_choice,
                        retrieval_scope=retrieval_scope,
                        section_weights=section_weights,
                        section_queries=section_queries_payload if retrieval_scope == "section_aware" else None,
                        rrf_k=rrf_k,
                        rrf_lexical_weight=rrf_lexical_weight,
                        top_candidates_for_rerank=top_candidates_for_rerank,
                        rerank_strategy=rerank_strategy,
                        rerank_batch_size=rerank_batch_size,
                        rerank_max_length=rerank_max_length,
                        include_section_scores=True,
                        deduplicate_families=deduplicate_families,
                        max_per_family=max_per_family,
                    )
                except ValueError as val_err:
                    st.error(f"Invalid filter parameter: {val_err}")
                    st.stop()
                elements = extract_invention_elements(
                    title=title_input,
                    abstract=desc_abstract,
                    description=desc_detail,
                    claims=claims_input,
                )
                explanations = build_patent_explanations(
                    query_text=query_to_execute,
                    elements=elements,
                    results_df=results_df,
                    model=search_engine.model,
                    retrieval_mode=retrieval_mode,
                    retrieval_scope=retrieval_scope,
                    calibrator=calibrator_obj,
                )
                st.session_state["last_search_results"] = {
                    "title": title_input,
                    "query_used": query_to_execute,
                    "results_df": results_df,
                    "novelty": novelty,
                    "elements": elements,
                    "explanations": explanations,
                    "calibration_metrics": cal_metrics_info,
                    "config": {
                        "mode": retrieval_mode,
                        "retrieval_scope": retrieval_scope,
                        "lexical_weight": lexical_weight,
                        "section_weights": novelty.get("section_weights", section_weights),
                        "model_name": model_name,
                    },
                }

    if "last_search_results" in st.session_state:
        bundle = st.session_state["last_search_results"]
        results_df = bundle["results_df"]
        novelty = bundle["novelty"]
        elements = bundle["elements"]
        explanations = bundle["explanations"]
        cfg = bundle["config"]

        st.markdown("### 📋 Executive Prior-Art Assessment")
        if results_df.empty and not novelty.get("filter_matched", True):
            st.warning(
                f"No patents matched the active filters "
                f"(IPC=`{novelty.get('ipc_filter') or 'All'}`, CPC=`{novelty.get('cpc_filter') or 'All'}`). "
                "Adjust or clear filters to broaden retrieval."
            )
        elif novelty.get("families_collapsed", 0) > 0:
            st.caption(
                f"Family deduplication collapsed **{novelty['families_collapsed']}** duplicate family members "
                f"across **{novelty.get('filtered_count', len(search_engine.patents))}** filtered records."
            )
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Retrieved Patents", f"{len(results_df)}", f"{novelty.get('elapsed_ms', 0.0)} ms")
        with m2:
            top_match_id = results_df["patent_id"].iloc[0] if not results_df.empty else "N/A"
            st.metric("Top Prior-Art Match", top_match_id)
        with m3:
            top_score = results_df["hybrid_score"].iloc[0] if not results_df.empty else 0.0
            st.metric("Top Overall Score", f"{top_score:.3f}")
        with m4:
            st.metric("Similarity Indicator", novelty["risk_label"].split()[0], f"{novelty['risk_score']}% overlap")

        st.info(
            f"⚖️ **Legal & Calibration Notice:** {novelty.get('disclaimer')} "
            f"(Score calibration status: `{novelty.get('score_calibration_status', 'uncalibrated_heuristic_similarity')}`)"
        )
        t_stats = novelty.get("temporal_stats") or {}
        if t_stats.get("retrieval_date_from") or t_stats.get("retrieval_date_to") or t_stats.get("target_priority_date"):
            st.caption(
                f"🗓️ **Temporal Controls:** Window=`{t_stats.get('retrieval_date_from') or '*'} .. {t_stats.get('retrieval_date_to') or '*'}` "
                f"(`{t_stats.get('date_basis')}`), Priority=`{t_stats.get('target_priority_date') or 'None'}` "
                f"(`{t_stats.get('eligibility_mode')}`) — excluded `{t_stats.get('excluded_out_of_window', 0)}` out-of-window, "
                f"`{t_stats.get('excluded_legal_ineligible', 0)}` post-priority, `{t_stats.get('undated_excluded', 0)}` undated."
            )

        # Gauge + Modality Breakdown + Section Score Chart
        st.markdown("---")
        col_gauge, col_radar, col_sec = st.columns([1, 1.2, 1.2])

        with col_gauge:
            st.subheader("🎯 Similarity Indicator")
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=novelty["risk_score"],
                title={"text": f"Similarity: {novelty['risk_label'].split('(')[0].strip()}", "font": {"size": 13}},
                number={"suffix": "%", "font": {"size": 32}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": novelty["risk_color"]},
                    "steps": [
                        {"range": [0, 40], "color": "rgba(16, 185, 129, 0.2)"},
                        {"range": [40, 70], "color": "rgba(245, 158, 11, 0.2)"},
                        {"range": [70, 100], "color": "rgba(239, 68, 68, 0.2)"},
                    ],
                },
            ))
            fig_gauge.update_layout(height=250, margin=dict(l=15, r=15, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_gauge, use_container_width=True)
            st.caption(novelty["summary"])

        with col_radar:
            st.subheader("📊 Retrieval Modality Scores")
            if not results_df.empty:
                top_bar_df = results_df.head(min(5, len(results_df)))
                fig_bar = go.Figure()
                fig_bar.add_trace(go.Bar(x=top_bar_df["patent_id"], y=top_bar_df["lexical_score"], name="BM25", marker_color="#3b82f6"))
                fig_bar.add_trace(go.Bar(x=top_bar_df["patent_id"], y=top_bar_df["semantic_score"], name="SBERT", marker_color="#8b5cf6"))
                if retrieval_mode in ("neural_rerank", "rrf_rerank") and "rerank_score" in top_bar_df.columns:
                    fig_bar.add_trace(go.Bar(x=top_bar_df["patent_id"], y=top_bar_df["rerank_score"], name="Cross-Enc", marker_color="#10b981"))
                fig_bar.add_trace(go.Bar(x=top_bar_df["patent_id"], y=top_bar_df["hybrid_score"], name="Final", marker_color="#f59e0b"))
                fig_bar.update_layout(
                    barmode="group",
                    height=260,
                    margin=dict(l=15, r=15, t=25, b=15),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    yaxis=dict(range=[0, 1.05]),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_bar, use_container_width=True)

        with col_sec:
            st.subheader("📑 Section-Wise Relevance")
            if not results_df.empty and "title_score" in results_df.columns:
                top_sec_df = results_df.head(min(5, len(results_df)))
                fig_sec = go.Figure()
                for sec_col, sec_lbl, clr in [
                    ("title_score", "Title", "#38bdf8"),
                    ("abstract_score", "Abstract", "#a78bfa"),
                    ("description_score", "Description", "#34d399"),
                    ("claims_score", "Claims", "#fbbf24"),
                ]:
                    if sec_col in top_sec_df.columns:
                        fig_sec.add_trace(go.Bar(x=top_sec_df["patent_id"], y=top_sec_df[sec_col], name=sec_lbl, marker_color=clr))
                fig_sec.update_layout(
                    barmode="group",
                    height=260,
                    margin=dict(l=15, r=15, t=25, b=15),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    yaxis=dict(range=[0, 1.05]),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_sec, use_container_width=True)

        # Claim-Level Evidence Mapping Section
        st.markdown("---")
        st.subheader("🧩 Claim-Level Evidence Mapping")
        if bundle.get("calibration_metrics"):
            cm = bundle["calibration_metrics"]
            st.caption(
                f"📏 **Empirical Confidence Calibration Active** (`{cm['evaluated_on']}`, n={cm['n_eval']}): "
                f"Brier={cm['brier_score']:.4f}, ECE={cm['ece']:.4f}, Threshold Acc={cm['threshold_accuracy']:.4f} "
                "(indicative textual probability only; NOT a legal finding)."
            )
        if elements and explanations:
            st.caption(
                "Extracted invention limitations (independent claim limitations prioritized first) compared against "
                "retrieved patent claims, descriptions, and abstracts. **Similarity alone cannot establish legal "
                "anticipation, obviousness, or patentability.**"
            )
            with st.expander(f"Extracted Invention Technical Elements ({len(elements)})", expanded=False):
                for el in elements:
                    c_tag = (
                        f" | `{el.get('limitation_id')}` ({el.get('claim_type')})"
                        if el.get("limitation_id") else f" | ({el.get('claim_type', 'non_claim')})"
                    )
                    st.markdown(f"- **{el['element_id']}** *({el['source']}{c_tag})*: {el['text']}")

            # Matrix summary across retrieved patents
            summary_rows = []
            for exp in explanations:
                cs = exp["claim_summary"]
                summary_rows.append({
                    "Rank": f"#{exp['rank']}",
                    "Patent ID": exp["patent_id"],
                    "Title": exp["title"][:60] + ("..." if len(exp["title"]) > 60 else ""),
                    "Overall Score": exp["overall_score"],
                    "Exact": cs["exact"],
                    "Partial": cs["partial"],
                    "Missing": cs["missing"],
                    "Direct Textual": cs.get("direct_textual", 0),
                    "Semantic-Only": cs.get("semantic_only", 0),
                    "Human Reviewed": cs.get("human_corrected", 0),
                })
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

            # Detailed element-by-element evidence viewer
            selected_pid = st.selectbox(
                "Inspect Detailed Element-to-Passage Evidence for Patent:",
                [f"#{e['rank']} [{e['patent_id']}] {e['title']}" for e in explanations],
            )
            chosen_exp = next(
                e for e in explanations if f"#{e['rank']} [{e['patent_id']}] {e['title']}" == selected_pid
            )
            if chosen_exp.get("claim_mappings"):
                ev_df = pd.DataFrame([
                    {
                        "Element": f"{m['element_id']} ({m.get('element_limitation_id') or m['element_source']}): {m['element_text']}",
                        "Status (Non-Legal)": (
                            f"{m['status']} [Human: {m.get('human_reviewer_id', '')}]"
                            if m.get("human_corrected") else m["status"]
                        ),
                        "Evidence Type": m.get("evidence_type", ""),
                        "Direct Text": m.get("direct_textual_score", m["keyword_overlap"]),
                        "Sem Sim": m["semantic_similarity"],
                        "Calibrated Conf": (
                            f"{m['calibrated_confidence']:.3f}" if m.get("is_calibrated") and m.get("calibrated_confidence") is not None
                            else "Uncalibrated"
                        ),
                        "Claim / Para ID": m.get("citation_ref") or m.get("identifier") or m.get("passage_location", m["section"]),
                        "Exact Supporting Passage": m["supporting_passage"],
                        "Exact Phrases": ", ".join(m.get("exact_phrase_matches", [])),
                        "Matched Terms": ", ".join(m["matched_terms"]),
                        "Missing Terms": ", ".join(m.get("missing_terms", [])),
                    }
                    for m in chosen_exp["claim_mappings"]
                ])
                st.dataframe(ev_df, use_container_width=True, hide_index=True)

                with st.expander("✏️ Human Reviewer: Grade or Correct Automated Claim-Element Match", expanded=False):
                    corr_elem_lbl = st.selectbox(
                        "Select Invention Element to Grade / Correct",
                        [f"{m['element_id']}: {m['element_text'][:80]}" for m in chosen_exp["claim_mappings"]],
                        key="inline_corr_elem_sel",
                    )
                    corr_m = next(
                        m for m in chosen_exp["claim_mappings"]
                        if f"{m['element_id']}: {m['element_text'][:80]}" == corr_elem_lbl
                    )
                    hc1, hc2 = st.columns([1, 2])
                    with hc1:
                        hc_rev = st.text_input("Reviewer ID", value="patent_examiner_1", key="inline_corr_rev")
                        hc_grade = st.selectbox(
                            "Human Match Grade",
                            list(VALID_CLAIM_LABELS),
                            index=list(VALID_CLAIM_LABELS).index(corr_m["status"]) if corr_m["status"] in VALID_CLAIM_LABELS else 1,
                            key="inline_corr_grade",
                        )
                        hc_ident = st.text_input(
                            "Corrected Claim / Paragraph ID (optional)",
                            value=corr_m.get("identifier", ""),
                            key="inline_corr_ident",
                        )
                    with hc2:
                        hc_passage = st.text_area(
                            "Corrected Supporting Passage (optional — leave as-is to keep automated passage)",
                            value=corr_m.get("supporting_passage", ""),
                            height=80,
                            key="inline_corr_pass",
                        )
                        hc_note = st.text_input(
                            "Reviewer Correction Rationale",
                            placeholder="Explain why the automated match was confirmed or corrected...",
                            key="inline_corr_note",
                        )
                    if st.button("💾 Save Claim-Element Grade / Correction", key="inline_save_corr_btn"):
                        try:
                            save_claim_match_correction(
                                patent_id=chosen_exp["patent_id"],
                                element_id=corr_m["element_id"],
                                element_text=corr_m["element_text"],
                                automated_status=corr_m.get("automated_status", corr_m["status"]),
                                human_status=hc_grade,
                                reviewer_id=hc_rev,
                                corrected_passage=hc_passage,
                                corrected_identifier=hc_ident,
                                rationale=hc_note,
                                query_text=bundle["query_used"],
                                evidence_type=corr_m.get("evidence_type", ""),
                            )
                            apply_human_corrections_to_mappings({chosen_exp["patent_id"]: chosen_exp["claim_mappings"]})
                            st.success(f"Saved human grade `{hc_grade}` for {chosen_exp['patent_id']} / {corr_m['element_id']}.")
                        except Exception as exc:
                            st.error(f"Could not save correction: {exc}")
        else:
            st.info("Provide a richer description or claim limitations to extract element-level evidence mappings.")

        # Explainable Ranked Search Results
        st.markdown("---")
        st.subheader(f"📑 Explainable Prior-Art Results ({len(explanations)} Patents)")

        for exp in explanations:
            cs = exp["claim_summary"]
            header_lbl = (
                f"#{exp['rank']} [{exp['patent_id']}] {exp['title']} — "
                f"Score: {exp['overall_score']:.3f} | Claims: {cs['exact']} Exact, {cs['partial']} Partial, {cs['missing']} Missing"
            )
            with st.expander(header_lbl, expanded=(exp["rank"] == 1)):
                col_info, col_metrics = st.columns([2.6, 1.2])
                with col_info:
                    prov_badge = (
                        "Verified Metadata" if exp.get("metadata_verified")
                        else ("Synthetic Demo Record" if exp.get("is_synthetic") else "Unverified / Partial Metadata")
                    )
                    fam_line = f"**Family ID:** `{exp.get('family_id') or 'N/A'}` (`{exp.get('family_id_source') or 'unknown'}`)"
                    if exp.get("family_size", 1) > 1 and exp.get("collapsed_family_members"):
                        fam_line += f" (collapsed {exp['family_size'] - 1} siblings: `{exp['collapsed_family_members']}`)"
                    st.markdown(
                        f"**CPC:** `{exp.get('cpc_class') or 'N/A'}` | **IPC:** `{exp.get('ipc_section') or 'N/A'}` | "
                        f"**Assignee:** `{exp.get('assignee') or 'N/A'}` | **Priority:** `{exp.get('priority_date') or 'N/A'}` | "
                        f"**Pub:** `{exp.get('publication_date') or 'N/A'}`"
                    )
                    st.caption(
                        f"{fam_line} | **Temporal:** `{exp.get('temporal_eligibility') or 'N/A'}` | "
                        f"**CPC Boost:** `+{exp.get('classification_boost', 0.0):.3f}` | "
                        f"**Provenance:** `{exp.get('data_provenance') or 'unspecified'}` (`{prov_badge}`)"
                    )
                    st.markdown("**Why This Patent Was Retrieved:**")
                    for reason in exp.get("reasons", []):
                        st.markdown(f"- {reason}")

                    if exp.get("matched_keywords"):
                        kw_html = "".join(f"<span class='keyword-badge-pos'>{kw}</span>" for kw in exp["matched_keywords"][:12])
                        st.markdown(f"**Matched Keywords:** {kw_html}", unsafe_allow_html=True)
                    if exp.get("missing_keywords"):
                        miss_html = "".join(f"<span class='keyword-badge-novel'>{kw}</span>" for kw in exp["missing_keywords"][:10])
                        st.markdown(f"**Unmatched Query Terms:** {miss_html}", unsafe_allow_html=True)

                    st.markdown("**Supporting Patent Passages:**")
                    for sp in exp.get("supporting_passages", [])[:3]:
                        st.markdown(
                            f"> **[{sp['patent_id']} | {sp['section']} | {sp['status']} (sim={sp['similarity']:.3f})]:** {sp['passage']}"
                        )

                    # Citation relationships for this patent
                    cit_info = (novelty.get("citation_network") or {}).get("per_patent", {}).get(exp["patent_id"], {})
                    bwd_c = cit_info.get("backward_citations", [])
                    fwd_c = cit_info.get("forward_citations", [])
                    if bwd_c or fwd_c:
                        st.caption(
                            f"🔗 **Citations:** Cites `{', '.join(bwd_c) if bwd_c else 'None'}` | "
                            f"Cited By `{', '.join(fwd_c) if fwd_c else 'None'}`"
                        )

                    # Human relevance feedback capture
                    fb_cols = st.columns([1.2, 1.2, 1.2, 2.4])
                    fb_path = "data/human_relevance_feedback.jsonl"
                    for col_f, lbl_f, rel_val in [
                        (fb_cols[0], "✅ Relevant (2)", 2),
                        (fb_cols[1], "🟡 Partial (1)", 1),
                        (fb_cols[2], "❌ Not Rel (0)", 0),
                    ]:
                        with col_f:
                            if st.button(lbl_f, key=f"fb_{exp['rank']}_{exp['patent_id']}_{rel_val}", use_container_width=True):
                                os.makedirs("data", exist_ok=True)
                                rec_fb = {
                                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                    "query": bundle["query_used"],
                                    "patent_id": exp["patent_id"],
                                    "family_id": exp.get("family_id", ""),
                                    "relevance_label": rel_val,
                                    "hybrid_score": exp["overall_score"],
                                }
                                with open(fb_path, "a", encoding="utf-8") as fbf:
                                    fbf.write(json.dumps(rec_fb) + "\n")
                                st.toast(f"Saved human label {rel_val} for {exp['patent_id']}")

                with col_metrics:
                    st.markdown("##### Score Decomposition")
                    st.progress(float(np.clip(exp["overall_score"], 0.0, 1.0)), text=f"Overall: {exp['overall_score']:.3f}")
                    st.progress(float(np.clip(exp["semantic_score"], 0.0, 1.0)), text=f"Semantic: {exp['semantic_score']:.3f}")
                    st.progress(float(np.clip(exp["lexical_score"], 0.0, 1.0)), text=f"Lexical BM25: {exp['lexical_score']:.3f}")
                    if retrieval_mode in ("neural_rerank", "rrf_rerank"):
                        st.progress(float(np.clip(exp["rerank_score"], 0.0, 1.0)), text=f"Cross-Encoder: {exp['rerank_score']:.3f}")

                    if exp.get("section_scores"):
                        st.markdown("##### Section Scores")
                        for sec_name, sec_val in exp["section_scores"].items():
                            st.caption(f"{sec_name.title()}: `{sec_val:.3f}`")

                    if str(exp.get("source_url", "")).strip():
                        st.link_button("🌐 Open Patent Source", exp["source_url"], use_container_width=True)

        cit_net = novelty.get("citation_network") or {}
        if cit_net.get("direct_links") or cit_net.get("co_citations"):
            with st.expander("🔗 Citation Network Relationships Across Retrieved Patents", expanded=False):
                if cit_net.get("direct_links"):
                    st.markdown("**Direct Citation Links:**")
                    st.dataframe(pd.DataFrame(cit_net["direct_links"]), use_container_width=True, hide_index=True)
                if cit_net.get("co_citations"):
                    st.markdown("**Shared Backward Citations (Co-Citations):**")
                    st.dataframe(pd.DataFrame(cit_net["co_citations"]), use_container_width=True, hide_index=True)

        fb_log_path = "data/human_relevance_feedback.jsonl"
        if os.path.exists(fb_log_path):
            with st.expander("🧑‍⚖️ Recorded Human Relevance Judgments", expanded=False):
                with open(fb_log_path, "r", encoding="utf-8") as fbf:
                    fb_rows = [json.loads(line) for line in fbf if line.strip()]
                if fb_rows:
                    fb_df = pd.DataFrame(fb_rows)
                    st.dataframe(fb_df.tail(50), use_container_width=True, hide_index=True)

        # Downloadable Patent Analysis Report
        st.markdown("---")
        st.subheader("📥 Download Prior-Art Analysis Report")
        qa_saved = st.session_state.get("query_analysis")
        md_report = generate_markdown_report(
            bundle["title"], bundle["query_used"], cfg, novelty, explanations, elements, qa_saved
        )
        html_report = generate_html_report(
            bundle["title"], bundle["query_used"], cfg, novelty, explanations, elements, qa_saved
        )
        json_report = generate_json_report(
            bundle["title"], bundle["query_used"], cfg, novelty, explanations, elements, qa_saved
        )
        dl1, dl2, dl3 = st.columns(3)
        with dl1:
            st.download_button(
                "📄 Download Markdown Report (.md)",
                data=md_report,
                file_name="patent_prior_art_report.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                "🌐 Download HTML Report (.html)",
                data=html_report,
                file_name="patent_prior_art_report.html",
                mime="text/html",
                use_container_width=True,
            )
        with dl3:
            st.download_button(
                "🧾 Download Structured JSON (.json)",
                data=json_report,
                file_name="patent_prior_art_report.json",
                mime="application/json",
                use_container_width=True,
            )


# ==============================================================================
# TAB 2: 2D SEMANTIC PATENT MAP (LANDSCAPE VISUALIZER)
# ==============================================================================
with tabs[1]:
    st.subheader("🌐 2D Semantic Patent Landscape Projection")
    st.markdown(
        "Dimensionality reduction (**PCA**) projects high-dimensional dense embeddings into a 2D topographic "
        "technology space. Each patent is clustered by domain, with the active invention query marked."
    )

    plot_df = search_engine.patents.copy()
    if "pca_x" in plot_df.columns and "pca_y" in plot_df.columns:
        hover_cols = [c for c in ["patent_id", "title", "cpc_class", "assignee"] if c in plot_df.columns]
        fig_map = px.scatter(
            plot_df,
            x="pca_x",
            y="pca_y",
            color="ipc_section",
            hover_data=hover_cols,
            title="Semantic Distribution of Indexed Patent Corpus",
            opacity=0.7,
            height=600,
            color_discrete_sequence=px.colors.qualitative.Plotly,
        )

        if "last_search_results" in st.session_state:
            bundle = st.session_state["last_search_results"]
            nov = bundle["novelty"]
            res_df_map = bundle["results_df"]
            if nov.get("query_coords"):
                qx, qy = nov["query_coords"]
                fig_map.add_trace(go.Scatter(
                    x=[qx],
                    y=[qy],
                    mode="markers+text",
                    name="📍 Current Invention Query",
                    marker=dict(size=18, color="#f59e0b", symbol="star", line=dict(color="white", width=2)),
                    text=["YOUR INVENTION"],
                    textposition="top center",
                ))
            if not res_df_map.empty and "pca_x" in res_df_map.columns:
                top_hit = res_df_map.iloc[0]
                fig_map.add_trace(go.Scatter(
                    x=[top_hit["pca_x"]],
                    y=[top_hit["pca_y"]],
                    mode="markers+text",
                    name="🎯 Top Prior-Art Hit",
                    marker=dict(size=14, color="#ef4444", symbol="diamond", line=dict(color="white", width=2)),
                    text=[f"TOP MATCH: {top_hit['patent_id']}"],
                    textposition="bottom center",
                ))

        fig_map.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)", title="Principal Component 1"),
            yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)", title="Principal Component 2"),
            legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_map, use_container_width=True)
    else:
        st.info("Insufficient records in current corpus to generate 2D projection.")


# ==============================================================================
# TAB 3: BENCHMARK & RESEARCH EVALUATION STUDIO
# ==============================================================================
with tabs[2]:
    st.subheader("📊 Research Benchmark & Cross-Domain Evaluation Studio")
    st.markdown(
        "Evaluates **P@5, P@10, Recall@10, Recall@50, MAP, MRR, graded nDCG@10 (0–3), VMRR@10 (`patent_tokenize`), Execution Latency**, "
        "and **non-parametric Wilcoxon + exact permutation testing with Holm-Bonferroni / BH correction**."
    )
    st.caption(f"ℹ️ **Precision@K Convention:** {PRECISION_K_CONVENTION_NOTE}")

    benchmark_path = "data/benchmark_queries.json"
    if os.path.exists(benchmark_path):
        if os.path.exists("data/benchmark_provenance.json"):
            with open("data/benchmark_provenance.json", "r", encoding="utf-8") as pf:
                b_prov = json.load(pf)
            if b_prov.get("is_synthetic"):
                st.warning(
                    "⚠️ **Benchmark Provenance Notice:** The bundled benchmark (`patents_real_benchmark.csv` / "
                    "`benchmark_queries.json`) contains **synthetic demonstration records** and programmatic family labels. "
                    "Use these results to compare pipeline behavior, NOT as verified real-world USPTO retrieval proof."
                )

        col_b1, col_b2 = st.columns([2, 1])
        with col_b1:
            split_choice = st.radio(
                "Benchmark Query Partition:",
                ["Held-Out Test Set (31 family-disjoint queries)", "Validation Split (21 queries, Alpha Tuning)", "Full Benchmark (52 queries)"],
                horizontal=True,
            )
        split_map = {
            "Held-Out Test Set (31 family-disjoint queries)": "test",
            "Validation Split (21 queries, Alpha Tuning)": "val",
            "Full Benchmark (52 queries)": "all",
        }
        selected_split = split_map[split_choice]

        b_btn1, b_btn2, b_btn3 = st.columns(3)
        with b_btn1:
            if st.button("🚀 Run Baseline & Section Sweep", type="primary", use_container_width=True):
                with st.spinner(f"Evaluating 7 retrieval pipelines on {split_choice}..."):
                    summary_df, sweep_df, per_q_df = evaluate_engine_benchmarks(
                        search_engine,
                        benchmark_path,
                        split_to_report=selected_split,
                        section_weights=section_weights,
                    )
                    st.session_state["benchmark_summary"] = summary_df
                    st.session_state["benchmark_sweep"] = sweep_df
                    st.session_state["benchmark_per_q"] = per_q_df

        with b_btn2:
            if st.button("🌐 Run Cross-Domain Generalization Test", use_container_width=True):
                with st.spinner("Evaluating Seen CPCs vs Unseen Cross-Domain CPCs (A, C, F)..."):
                    cd_df, cat_df = evaluate_cross_domain(
                        search_engine, benchmark_path, section_weights=section_weights
                    )
                    st.session_state["cross_domain_df"] = cd_df
                    st.session_state["per_category_df"] = cat_df

        with b_btn3:
            if st.button("🔬 Run Full 6-Comparison Research Suite", use_container_width=True):
                with st.spinner("Running all 6 experimental comparisons and saving tables & PNG figures to results/..."):
                    suite = run_comprehensive_research_suite(
                        csv_path="data/patents_real_benchmark.csv",
                        benchmark_queries_path=benchmark_path,
                        results_dir="results",
                        base_model_name="sentence-transformers/all-MiniLM-L6-v2",
                    )
                    st.session_state["research_suite"] = suite
                    st.session_state["cross_domain_df"] = suite["cross_domain_df"]
                    st.session_state["per_category_df"] = suite["per_category_df"]

        if "benchmark_summary" in st.session_state:
            summary_df = st.session_state["benchmark_summary"]
            sweep_df = st.session_state["benchmark_sweep"]

            st.markdown("### 🏆 Standardized Pipeline Comparison & Statistical Significance")
            st.dataframe(summary_df, use_container_width=True)

            col_g1, col_g2 = st.columns(2)
            with col_g1:
                ks = [1, 5, 10]
                fig_pk = go.Figure()
                for method in summary_df.index:
                    y_vals = [summary_df.loc[method, f"P@{k}"] for k in ks]
                    fig_pk.add_trace(go.Scatter(x=ks, y=y_vals, mode="lines+markers", name=method))
                fig_pk.update_layout(
                    title="Precision @ K Comparison",
                    xaxis=dict(title="Cutoff (K)", tickvals=ks),
                    yaxis=dict(title="Precision", range=[0, 1.05]),
                    height=350,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    legend=dict(orientation="h", y=-0.25),
                )
                st.plotly_chart(fig_pk, use_container_width=True)

            with col_g2:
                r_ks = [5, 10, 50]
                fig_rk = go.Figure()
                for method in summary_df.index:
                    y_vals = [summary_df.loc[method, f"Recall@{k}"] for k in r_ks]
                    fig_rk.add_trace(go.Scatter(x=r_ks, y=y_vals, mode="lines+markers", name=method))
                fig_rk.update_layout(
                    title="Recall @ K Comparison (up to Recall@50)",
                    xaxis=dict(title="Cutoff (K)", tickvals=r_ks),
                    yaxis=dict(title="Recall", range=[0, 1.05]),
                    height=350,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    legend=dict(orientation="h", y=-0.25),
                )
                st.plotly_chart(fig_rk, use_container_width=True)

            col_g3, col_g4 = st.columns(2)
            with col_g3:
                fig_map = px.bar(
                    summary_df.reset_index(),
                    x="Method",
                    y=["MAP", "MRR", "nDCG@10"],
                    barmode="group",
                    title="MAP, MRR & nDCG@10 Quality Comparison",
                    height=360,
                )
                fig_map.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.25))
                st.plotly_chart(fig_map, use_container_width=True)

            with col_g4:
                y_col = "Val_MAP" if "Val_MAP" in sweep_df.columns else "MAP"
                fig_sweep = px.line(
                    sweep_df,
                    x="Alpha",
                    y=y_col,
                    markers=True,
                    title="Validation Alpha Sweep (Convex Lexical vs Semantic Balance)",
                    height=360,
                )
                fig_sweep.update_traces(line_color="#10b981", marker=dict(size=8))
                fig_sweep.update_layout(
                    xaxis_title="Alpha (Weight on BM25 Lexical)",
                    yaxis_title="Validation MAP",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_sweep, use_container_width=True)

        # Load precomputed research suite CSVs if present on disk
        pairwise_csv = "results/pairwise_comparisons.csv"
        if "research_suite" in st.session_state:
            st.markdown("### 🔬 Six Required Pairwise Research Comparisons (Saved in `results/`)")
            st.dataframe(st.session_state["research_suite"]["pairwise_df"], use_container_width=True, hide_index=True)
        elif os.path.exists(pairwise_csv):
            st.markdown("### 🔬 Saved Research Suite Pairwise Comparisons (`results/pairwise_comparisons.csv`)")
            st.dataframe(pd.read_csv(pairwise_csv), use_container_width=True, hide_index=True)

        cd_csv = "results/cross_domain_comparison.csv"
        cat_csv = "results/per_category_metrics.csv"
        cd_df_show = st.session_state.get("cross_domain_df")
        cat_df_show = st.session_state.get("per_category_df")
        if cd_df_show is None and os.path.exists(cd_csv):
            cd_df_show = pd.read_csv(cd_csv)
        if cat_df_show is None and os.path.exists(cat_csv):
            cat_df_show = pd.read_csv(cat_csv)

        if cd_df_show is not None:
            st.markdown("### 🌐 Cross-Domain Generalization (Seen vs Unseen CPC Categories)")
            st.dataframe(cd_df_show, use_container_width=True, hide_index=True)
            fig_cd = px.bar(
                cd_df_show,
                x="Method",
                y="MAP",
                color="Domain Partition",
                barmode="group",
                title="Same-Domain vs Unseen Cross-Domain MAP",
                height=360,
            )
            fig_cd.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_cd, use_container_width=True)

        if cat_df_show is not None:
            with st.expander("📂 Per-Technology Category Breakdown", expanded=False):
                st.dataframe(cat_df_show, use_container_width=True, hide_index=True)
    else:
        st.warning("Ground-truth benchmark query file not detected in `data/benchmark_queries.json`.")

    # ------------------------------------------------------------------
    # NEXT-5 RESEARCH UPGRADES STUDIO PANELS
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("🧪 Authentic Benchmark, Validation, Model Comparison & Reproducibility")

    r_btn1, r_btn2, r_btn3, r_btn4, r_btn5 = st.columns(5)
    with r_btn1:
        if st.button("📜 Authentic Benchmark", use_container_width=True):
            if os.path.exists("data/patents_authentic_ccdv.csv") and os.path.exists("data/real_benchmark_queries.json"):
                with st.spinner("Evaluating on authentic patent abstracts + graded qrels..."):
                    st.session_state["real_bench_res"] = evaluate_real_benchmark()
            else:
                st.error("Missing `data/patents_authentic_ccdv.csv` or `data/real_benchmark_queries.json`.")
    with r_btn2:
        if st.button("🎯 Validate Claim Mapping", use_container_width=True):
            if os.path.exists("data/claim_mapping_validation_dataset.json"):
                with st.spinner("Running claim-element validation & Group-KFold CV calibration..."):
                    st.session_state["claim_val_res"] = evaluate_claim_mapping_pipeline(
                        "data/claim_mapping_validation_dataset.json", search_engine.model
                    )
            else:
                st.error("Missing `data/claim_mapping_validation_dataset.json`.")
    with r_btn3:
        if st.button("🧬 Compare SBERT Models", use_container_width=True):
            with st.spinner("Comparing General SBERT, Fine-Tuned SBERT & PatentSBERTa..."):
                st.session_state["model_comp_df"] = compare_embedding_models_identically()
    with r_btn4:
        if st.button("⚡ Cross-Encoder Speed", use_container_width=True):
            with st.spinner("Benchmarking fixed vs. batched vs. adaptive Cross-Encoder latency..."):
                st.session_state["ce_lat_df"] = benchmark_cross_encoder_optimization()
    with r_btn5:
        if st.button("🕒 Temporal Evaluation", use_container_width=True):
            if os.path.exists("data/benchmark_queries.json"):
                with st.spinner("Running temporal prior-art cutoff evaluation (pub_date <= cutoff_date)..."):
                    st.session_state["temporal_eval_res"] = evaluate_temporal_prior_art(
                        search_engine=search_engine,
                        benchmark_queries_path="data/benchmark_queries.json",
                    )
            else:
                st.error("Missing `data/benchmark_queries.json`.")

    # Priority 4 Display: Temporal Prior-Art Evaluation
    temp_res = st.session_state.get("temporal_eval_res")
    if temp_res is not None:
        st.markdown("#### 🕒 Temporal Prior-Art Cutoff Evaluation (`publication_date <= cutoff_date`)")
        t_aud = temp_res["audit"]
        st.caption(
            f"Queries: `{t_aud['queries_evaluated']}` | Pre-cutoff eligible docs: `{t_aud['pre_cutoff_eligible_relevant_docs']}` | "
            f"Post-cutoff excluded: `{t_aud['post_cutoff_relevant_docs_excluded']}` | "
            f"Enforced Future Leakage: `{t_aud['enforced_max_future_leakage']}` | "
            f"Unfiltered Future Leakage: `{t_aud['unfiltered_max_future_leakage']}`"
        )
        st.dataframe(temp_res["summary_df"], use_container_width=True, hide_index=True)
    elif os.path.exists("results/temporal_evaluation.csv"):
        st.markdown("#### 🕒 Saved Temporal Prior-Art Evaluation (`results/temporal_evaluation.csv`)")
        st.dataframe(pd.read_csv("results/temporal_evaluation.csv"), use_container_width=True, hide_index=True)

    # Priority 5 Display: Scalability Benchmark (1k -> 100k)
    scale_csv_100k = "results/scale_benchmark_100k.csv"
    scale_csv_hupd = "results/scale_benchmark.csv"
    if os.path.exists(scale_csv_100k):
        st.markdown("#### 📈 Large-Scale Vector Index & Corpus Scalability (`1,000 → 100,000` Records)")
        st.dataframe(pd.read_csv(scale_csv_100k), use_container_width=True, hide_index=True)
    elif os.path.exists(scale_csv_hupd):
        st.markdown("#### 📈 Unique HUPD Collection Scalability (`results/scale_benchmark.csv`)")
        st.dataframe(pd.read_csv(scale_csv_hupd), use_container_width=True, hide_index=True)

    # Priority 1 Display: Authentic Benchmark + Human Review Workflow
    real_res = st.session_state.get("real_bench_res")
    real_csv_disk = "results/real_benchmark_summary.csv"
    if real_res is not None:
        st.markdown("#### 📜 Authentic Patent Benchmark (`patents_authentic_ccdv.csv`)")
        st.caption(
            f"Qrels Status: `{real_res['qrels_audit']['benchmark_grade_status']}` | "
            f"Judgments: {real_res['qrels_audit']['total_judgments']} | "
            f"Cohen's κ: `{real_res['kappa'].get('kappa', 'N/A (single reviewer)')}`"
        )
        st.dataframe(real_res["summary_df"], use_container_width=True, hide_index=True)
    elif os.path.exists(real_csv_disk):
        st.markdown("#### 📜 Saved Authentic Patent Benchmark (`results/real_benchmark_summary.csv`)")
        st.dataframe(pd.read_csv(real_csv_disk), use_container_width=True, hide_index=True)

    if os.path.exists("data/real_benchmark_queries.json") and os.path.exists("data/patents_authentic_ccdv.csv"):
        with st.expander("🧑‍⚖️ Human Examiner Relevance Review Studio (Graded 0–3 Qrels)", expanded=False):
            with open("data/real_benchmark_queries.json", "r", encoding="utf-8") as rqf:
                real_qs = json.load(rqf)
            auth_df = pd.read_csv("data/patents_authentic_ccdv.csv")
            q_choices = {f"{q['query_id']}: {q['query']}": q["query_id"] for q in real_qs}
            sel_q_lbl = st.selectbox("Select Real Benchmark Query", list(q_choices.keys()), key="rev_q_sel")
            sel_qid = q_choices[sel_q_lbl]
            pid_input = st.selectbox("Select Authentic Patent ID", auth_df["patent_id"].tolist()[:150], key="rev_pid_sel")
            matched_row = auth_df[auth_df["patent_id"] == pid_input].iloc[0]
            st.caption(f"**{matched_row['title']}** ({matched_row['ipc_section']})")
            st.write(matched_row["abstract"])
            rc1, rc2 = st.columns([1, 2])
            with rc1:
                grade_val = st.selectbox(
                    "Graded Relevance (0-3)",
                    [0, 1, 2, 3],
                    format_func=lambda g: RELEVANCE_GRADE_LABELS[g],
                    key="rev_grade",
                )
                rev_name = st.text_input("Reviewer ID", value="examiner_1", key="rev_name")
            with rc2:
                rev_notes = st.text_area("Relevance Rationale", placeholder="Why is this patent anticipatory/related/unrelated?", key="rev_notes")
            if st.button("💾 Save Human-Reviewed Relevance Judgment", key="save_qrel_btn"):
                save_human_qrel_judgment(
                    query_id=sel_qid,
                    patent_id=pid_input,
                    relevance_grade=grade_val,
                    reviewer_id=rev_name,
                    rationale=rev_notes,
                    review_status="human_reviewed",
                )
                aud = verify_human_qrels_integrity(corpus_csv="data/patents_authentic_ccdv.csv")
                kap = compute_inter_annotator_kappa()
                st.success(
                    f"Saved human judgment for {sel_qid} -> {pid_input}. "
                    f"Status: {aud['benchmark_grade_status']} | κ: {kap.get('kappa', 'single reviewer')}"
                )

    # Priority 2 Display: Claim Mapping Validation
    claim_val_res = st.session_state.get("claim_val_res")
    claim_val_disk = "results/claim_mapping_validation_report.json"
    if claim_val_res is None and os.path.exists(claim_val_disk):
        with open(claim_val_disk, "r", encoding="utf-8") as cvf:
            claim_val_res = json.load(cvf)
    if claim_val_res is not None:
        st.markdown("#### 🎯 Claim-Element Mapping Validation (`Exact` / `Partial` / `Missing`)")
        cv1, cv2, cv3, cv4 = st.columns(4)
        cv1.metric("Threshold Accuracy", f"{claim_val_res['accuracy']:.3f}")
        cv2.metric("Macro-F1", f"{claim_val_res['macro_f1']:.3f}")
        oof = claim_val_res.get("cv_calibration", {})
        cv3.metric("5-Fold Calibrator Acc", f"{oof.get('oof_calibrator_accuracy', 0.0):.3f}")
        cv4.metric("5-Fold Brier / ECE", f"{oof.get('oof_brier_score', 0.0):.3f} / {oof.get('oof_ece', 0.0):.3f}")
        cm_data = claim_val_res["confusion_matrix"]
        cm_df = pd.DataFrame(
            cm_data["matrix"],
            index=[f"Gold: {l}" for l in cm_data["labels"]],
            columns=[f"Pred: {l}" for l in cm_data["labels"]],
        )
        st.dataframe(cm_df, use_container_width=True)
        if claim_val_res.get("errors"):
            with st.expander(f"🔍 Inspect {len(claim_val_res['errors'])} Misclassified Pairs", expanded=False):
                st.dataframe(pd.DataFrame(claim_val_res["errors"])[["pair_id", "domain", "label", "predicted_label", "semantic_similarity", "keyword_overlap", "rationale"]], use_container_width=True, hide_index=True)

    # Priority 3 Display: Identical Model Comparison
    mc_show = st.session_state.get("model_comp_df")
    if mc_show is None and os.path.exists("results/model_comparison.csv"):
        mc_show = pd.read_csv("results/model_comparison.csv")
    if mc_show is not None:
        st.markdown("#### 🧬 Identical-Condition Embedding Model Comparison (`results/model_comparison.csv`)")
        st.dataframe(mc_show, use_container_width=True, hide_index=True)

    # Priority 4 Display: Cross-Encoder Latency Optimization
    ce_show = st.session_state.get("ce_lat_df")
    if ce_show is None and os.path.exists("results/rerank_latency_benchmark.csv"):
        ce_show = pd.read_csv("results/rerank_latency_benchmark.csv")
    if ce_show is not None:
        st.markdown("#### ⚡ Cross-Encoder Latency Optimization (`results/rerank_latency_benchmark.csv`)")
        st.dataframe(ce_show, use_container_width=True, hide_index=True)

    # Priority 5 Display: Reproducible Run Manifests
    manifest_files = sorted(glob.glob("results/run_manifest_*.json"))
    if manifest_files:
        with st.expander("🔐 Reproducibility Manifests & Dataset SHA-256 Versions", expanded=False):
            sel_mf = st.selectbox("Select Run Manifest", manifest_files, key="mf_sel")
            with open(sel_mf, "r", encoding="utf-8") as mf_f:
                st.json(json.load(mf_f))


# ==============================================================================
# TAB 4: MODEL FINE-TUNING & DOMAIN ADAPTATION STUDIO
# ==============================================================================
with tabs[3]:
    st.subheader("🚀 Model Training & Domain Adaptation Studio")
    st.markdown(
        "Fine-tune dense sentence transformer embeddings directly on patent triplets "
        "using **Multiple Negatives Ranking Loss (MNRL)** with genuine measured loss tracking."
    )

    col_tr1, col_tr2 = st.columns([1, 1])
    with col_tr1:
        st.markdown("#### Fine-Tuning Hyperparameters")
        train_epochs = st.slider("Training Epochs", 1, 5, 2)
        train_batch = st.select_slider("Batch Size", [2, 4, 8, 16], value=4)
        warmup_steps = st.slider("Warmup Steps", 1, 20, 5)
        holdout_mode = st.checkbox(
            "Hold Out Cross-Domain Categories (Exclude MedTech, Biotech, Materials, Mechanical for Zero-Shot Evaluation)",
            value=False,
        )

        pairs_path = "data/patent_training_pairs.json"
        if os.path.exists(pairs_path):
            with open(pairs_path) as f:
                pair_count = len(json.load(f))
            st.info(f"Loaded **{pair_count}** patent anchor-positive-negative triplets from `{pairs_path}`.")
        else:
            st.error("Training dataset `data/patent_training_pairs.json` missing.")

        if st.button("🔥 Start Patent Model Fine-Tuning", type="primary", use_container_width=True):
            target_out = "models/patent_domain_holdout" if holdout_mode else "models/patent_hybrid_finetuned"
            excl = (
                ["glucose", "raman", "lipid", "mrna", "microelectrode", "hydration", "graphene", "mof", "wind turbine", "magnetic bearings"]
                if holdout_mode else None
            )
            with st.spinner("Fine-tuning SentenceTransformer with PyTorch on patent triplets..."):
                trainer = PatentModelTrainer(
                    base_model_name="sentence-transformers/all-MiniLM-L6-v2",
                    output_dir=target_out,
                )
                train_result = trainer.train(
                    dataset_path=pairs_path,
                    epochs=train_epochs,
                    batch_size=train_batch,
                    warmup_steps=warmup_steps,
                    exclude_substrings=excl,
                )
                st.session_state["train_result"] = train_result
                st.success(f"Fine-tuning completed in {train_result['elapsed_seconds']}s! Saved to `{train_result['output_dir']}`.")
                st.rerun()

    with col_tr2:
        st.markdown("#### Checkpoint Status & Genuine Training History")
        metrics_file = "models/patent_hybrid_finetuned/training_metrics.json"
        tr = st.session_state.get("train_result")
        if tr is None and os.path.exists(metrics_file):
            try:
                with open(metrics_file, "r", encoding="utf-8") as f:
                    tr = json.load(f)
            except Exception:
                tr = None

        if tr:
            st.success("✅ **Fine-Tuned Patent Model Found:** ready and selectable in the sidebar!")
            m_col1, m_col2, m_col3 = st.columns(3)
            with m_col1:
                st.metric("Training Triplets", f"{tr.get('training_samples', 'N/A')}")
            with m_col2:
                st.metric("Validation Triplets", f"{tr.get('validation_samples', 'N/A')}")
            with m_col3:
                st.metric("Elapsed Time", f"{tr.get('elapsed_seconds', 'N/A')} s")

            if tr.get("step_losses"):
                step_df = pd.DataFrame(tr["step_losses"])
                fig_step = px.line(step_df, x="step", y="loss", title="Measured Step-by-Step Training Loss (AdamW + MNRL)")
                fig_step.update_traces(line_color="#3b82f6")
                fig_step.update_layout(height=260, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_step, use_container_width=True)

            if tr.get("loss_curve"):
                st.markdown("**Epoch-Level Validation Metrics:**")
                st.dataframe(pd.DataFrame(tr["loss_curve"]), use_container_width=True)
        elif has_finetuned:
            st.success("✅ **Fine-Tuned Patent Model Found:** `models/patent_hybrid_finetuned` is selectable in the sidebar.")
        else:
            st.info("No local fine-tuned model checkpoint yet. Click 'Start Patent Model Fine-Tuning' to train.")


# ==============================================================================
# TAB 5: DATASET EXPLORER & INGESTION
# ==============================================================================
with tabs[4]:
    st.subheader("📁 Patent Corpus Management & Live Ingestion")

    col_up1, col_up2 = st.columns([1, 1])
    with col_up1:
        st.markdown("#### Ingest USPTO Corpus (Verified Metadata Priority)")
        st.markdown("Select a source. Never fabricates patent IDs, claims, dates, or assignees.")
        ingest_source = st.selectbox(
            "USPTO Data Source",
            [
                ("Auto (PatentsView API → HUPD → ccdv abstracts)", "auto"),
                ("Harvard USPTO Patent Dataset (HUPD/hupd)", "hupd"),
                ("PatentsView PatentSearch API v1 (requires PATENTSVIEW_API_KEY)", "patentsview"),
                ("ccdv/patent-classification (abstract + IPC label only)", "ccdv"),
            ],
            format_func=lambda x: x[0],
        )[1]
        if st.button("⚡ Download USPTO Patent Corpus", use_container_width=True):
            with st.spinner(f"Downloading patent records via source='{ingest_source}'..."):
                res_df_dl = download_and_format(1000, "data/uspto_patents_large.csv", source=ingest_source)
                if res_df_dl is not None and not res_df_dl.empty:
                    st.success(f"Saved {len(res_df_dl)} records to `data/uspto_patents_large.csv` with provenance manifest!")
                    st.cache_resource.clear()
                    st.rerun()
                else:
                    st.error("Download failed or returned no records. Check network/API key configuration.")

    with col_up2:
        st.markdown("#### Upload Custom Patent CSV / Portfolio")
        uploaded_file = st.file_uploader("Upload CSV containing (patent_id, title, abstract[, description, claims])", type=["csv"])
        if uploaded_file is not None:
            user_df = pd.read_csv(uploaded_file).fillna("")
            user_path = f"data/custom_{uploaded_file.name}"
            user_df.to_csv(user_path, index=False)
            st.success(f"Uploaded `{len(user_df)}` custom patents to `{user_path}`!")
            st.cache_resource.clear()

    st.markdown("---")
    st.subheader(f"📊 Active Corpus Explorer: `{corpus_choice}` ({len(search_engine.patents):,} records)")

    q_path_hint = "data/real_benchmark_queries.json" if prov_summary["synthetic_records"] == 0 else "data/benchmark_queries.json"
    qrels_hint = "data/human_qrels_real_benchmark.json" if prov_summary["synthetic_records"] == 0 else None
    ds_audit = audit_dataset_quality(search_engine.patents, queries_path=q_path_hint, qrels_path=qrels_hint)
    st.info(
        f"**Dataset Authenticity Audit Status:** `{ds_audit['authenticity_status']}` | "
        f"**Mixed Synthetic/Real:** `{ds_audit.get('mixed_synthetic_and_real', False)}` | "
        f"**Label Origins:** `{', '.join(ds_audit.get('relevance_label_origins', []))}`"
    )
    for w_msg in ds_audit.get("warnings", []):
        st.warning(w_msg)

    qa_c1, qa_c2, qa_c3, qa_c4 = st.columns(4)
    qa_c1.metric(
        "Valid Pub IDs / Invalid",
        f"{ds_audit.get('valid_publication_identifiers', 0):,}",
        f"{ds_audit.get('invalid_publication_identifiers', 0):,} unverified/non-standard",
    )
    qa_c2.metric(
        "Valid Source URLs / Matched",
        f"{ds_audit.get('valid_source_urls', 0):,}",
        f"{ds_audit.get('url_identifier_matches', 0):,} match pub ID",
    )
    qa_c3.metric(
        "Duplicate IDs / Abstracts",
        f"{ds_audit.get('duplicate_patent_id_count', 0):,} / {ds_audit.get('duplicate_abstract_count', 0):,}",
        f"Missing title/abs: {ds_audit.get('missing_title_count', 0)}/{ds_audit.get('missing_abstract_count', 0)}",
    )
    qa_c4.metric(
        "Pub Date / Retrieval Date",
        f"{ds_audit['coverage_pct'].get('publication_date', 0.0)}%",
        f"Retrieved TS: {ds_audit['coverage_pct'].get('retrieved_at_utc', 0.0)}%",
    )

    p_col1, p_col2, p_col3, p_col4 = st.columns(4)
    p_col1.metric(
        "Unique Records / Pubs",
        f"{prov_summary['unique_records']:,}",
        f"{prov_summary['unique_publications']:,} pub | {prov_summary['unique_applications']:,} app",
    )
    p_col2.metric(
        "Verified Families / Citations",
        f"{prov_summary['unique_verified_families']:,} / {prov_summary.get('verified_citation_records', 0):,}",
        f"Derived dedup keys: {prov_summary['derived_dedup_keys']:,} (unverified)",
    )
    p_col3.metric(
        "Synthetic Demo Records",
        f"{prov_summary['synthetic_records']:,}",
        f"{prov_summary.get('assignee_populated_pct', 0.0)}% assignee metadata",
    )
    p_col4.metric(
        "Claims / Priority Date",
        f"{prov_summary['claims_populated_pct']}%",
        f"{prov_summary.get('priority_date_populated_pct', 0.0)}% priority dates",
    )
    if prov_summary["provenance_sources"]:
        st.caption(f"**Recorded Provenance Sources:** {', '.join(prov_summary['provenance_sources'])}")

    # Section completeness summary
    sec_cov = {
        sec.title(): f"{(search_engine.patents[sec].astype(str).str.strip() != '').mean() * 100:.1f}%"
        for sec in ("title", "abstract", "description", "claims")
    }
    st.caption(f"**Section Populated Coverage:** {sec_cov}")

    col_stat1, col_stat2 = st.columns(2)
    with col_stat1:
        if "ipc_section" in search_engine.patents.columns:
            domain_counts = search_engine.patents["ipc_section"].value_counts().reset_index()
            domain_counts.columns = ["Domain", "Count"]
            fig_donut = px.pie(domain_counts, names="Domain", values="Count", hole=0.5, title="Corpus Technological Sectors")
            fig_donut.update_layout(height=300, paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_donut, use_container_width=True)

    with col_stat2:
        words_per_doc = search_engine.patents["text"].apply(lambda x: len(str(x).split()))
        fig_hist = px.histogram(words_per_doc, nbins=30, title="Document Word Count Distribution", labels={"value": "Words"})
        fig_hist.update_layout(height=300, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
        st.plotly_chart(fig_hist, use_container_width=True)

    st.markdown("#### Browse Corpus Records")
    search_term = st.text_input("Filter records by keyword:", placeholder="Filter by title, assignee, or CPC code...")
    display_df = search_engine.patents.copy()
    if search_term.strip():
        display_df = display_df[
            display_df["title"].str.contains(search_term, case=False, na=False)
            | display_df["abstract"].str.contains(search_term, case=False, na=False)
            | display_df["patent_id"].str.contains(search_term, case=False, na=False)
        ]

    cols_to_show = [
        c for c in ["patent_id", "family_id", "title", "cpc_class", "ipc_section", "assignee", "filing_date", "data_provenance"]
        if c in display_df.columns
    ]
    st.dataframe(display_df[cols_to_show].head(100), use_container_width=True)


# ==============================================================================
# TAB 6: EXPERT REVIEW, CLAIM CORRECTION & ANNOTATION EXPORT STUDIO
# ==============================================================================
with tabs[5]:
    st.subheader("🧑‍⚖️ Expert Review, Claim-Element Grading & Evaluation Export Studio")
    st.caption(
        "Independent expert examiners can rate retrieved patents, mark relevant/irrelevant results, "
        "grade and correct individual claim-element matches, and export annotated evaluation data. "
        "**Similarity alone cannot establish legal anticipation, obviousness, or patentability.**"
    )

    exp_rev_id = st.text_input(
        "Active Expert Reviewer ID",
        value="patent_examiner_1",
        help="Must be a real non-reserved reviewer identifier (e.g., patent_examiner_1, dr_smith).",
        key="tab6_reviewer_id",
    )

    bundle_live = st.session_state.get("last_search_results")
    col_r1, col_r2 = st.columns([1, 1])

    with col_r1:
        st.markdown("#### 1. Rate Retrieved Patents & Mark Relevant / Irrelevant")
        if bundle_live and bundle_live.get("explanations"):
            exps_live = bundle_live["explanations"]
            sel_pat_lbl = st.selectbox(
                "Select Retrieved Patent",
                [f"#{e['rank']} [{e['patent_id']}] {e['title']}" for e in exps_live],
                key="tab6_pat_sel",
            )
            chosen_pat = next(
                e for e in exps_live if f"#{e['rank']} [{e['patent_id']}] {e['title']}" == sel_pat_lbl
            )
            st.caption(
                f"Overall Score: `{chosen_pat['overall_score']:.3f}` | "
                f"Pub Date: `{chosen_pat.get('publication_date') or 'N/A'}` | "
                f"Provenance: `{chosen_pat.get('data_provenance') or 'N/A'}`"
            )
            pr_mark = st.radio(
                "Relevance Decision",
                ["Relevant", "Irrelevant"],
                horizontal=True,
                key="tab6_rel_mark",
            )
            pr_grade = st.selectbox(
                "Graded Prior-Art Score (0–3)",
                [0, 1, 2, 3],
                index=2 if pr_mark == "Relevant" else 0,
                format_func=lambda g: RELEVANCE_GRADE_LABELS[g],
                key="tab6_pat_grade",
            )
            pr_rationale = st.text_area(
                "Examiner Rationale",
                placeholder="Explain why this reference is relevant/irrelevant prior art...",
                height=75,
                key="tab6_pat_rat",
            )
            pr_corr = st.text_input(
                "Reviewer Correction / Classification Note (optional)",
                placeholder="e.g., Correct CPC to H01M 10/0562 or note missing priority link...",
                key="tab6_pat_corr",
            )
            if st.button("💾 Save Patent Review Judgment", type="primary", key="tab6_save_pat_btn"):
                try:
                    save_expert_patent_review(
                        query_text=bundle_live["query_used"],
                        patent_id=chosen_pat["patent_id"],
                        relevance_grade=pr_grade,
                        is_relevant=(pr_mark == "Relevant"),
                        reviewer_id=exp_rev_id,
                        rationale=pr_rationale,
                        reviewer_correction=pr_corr,
                        corpus_provenance=chosen_pat.get("data_provenance", ""),
                        hybrid_score=chosen_pat["overall_score"],
                    )
                    st.success(f"Saved `{pr_mark}` (grade {pr_grade}) review for `{chosen_pat['patent_id']}`.")
                except Exception as exc:
                    st.error(f"Review validation error: {exc}")
        else:
            st.info("Run a search in Tab 1 (`🔎 Prior-Art Search & Evidence`) to review live retrieved patents and claims.")

    with col_r2:
        st.markdown("#### 2. Grade & Correct Individual Claim-Element Matches")
        if bundle_live and bundle_live.get("explanations"):
            chosen_pat_c = next(
                e for e in bundle_live["explanations"]
                if f"#{e['rank']} [{e['patent_id']}] {e['title']}" == st.session_state.get("tab6_pat_sel", "")
            )
            c_maps = chosen_pat_c.get("claim_mappings", [])
            if c_maps:
                sel_el_lbl = st.selectbox(
                    "Select Claim / Technical Element",
                    [f"{m['element_id']} ({m.get('automated_status', m['status'])} | {m.get('evidence_type', '')}): {m['element_text'][:70]}" for m in c_maps],
                    key="tab6_el_sel",
                )
                chosen_m = next(
                    m for m in c_maps
                    if f"{m['element_id']} ({m.get('automated_status', m['status'])} | {m.get('evidence_type', '')}): {m['element_text'][:70]}" == sel_el_lbl
                )
                st.caption(
                    f"**Automated:** `{chosen_m.get('automated_status', chosen_m['status'])}` | "
                    f"**Evidence Type:** `{chosen_m.get('evidence_type', '')}` | "
                    f"**Citation:** `{chosen_m.get('citation_ref', chosen_m['section'])}`"
                )
                ce_grade = st.selectbox(
                    "Expert Claim-Element Grade",
                    list(VALID_CLAIM_LABELS),
                    index=list(VALID_CLAIM_LABELS).index(chosen_m["status"]) if chosen_m["status"] in VALID_CLAIM_LABELS else 1,
                    key="tab6_ce_grade",
                )
                ce_ident = st.text_input(
                    "Corrected Claim / Paragraph ID",
                    value=chosen_m.get("identifier", ""),
                    key="tab6_ce_ident",
                )
                ce_pass = st.text_area(
                    "Corrected Supporting Patent Passage",
                    value=chosen_m.get("supporting_passage", ""),
                    height=75,
                    key="tab6_ce_pass",
                )
                ce_rat = st.text_input(
                    "Claim-Element Grading Rationale",
                    placeholder="Confirm direct disclosure or note why semantic match is non-anticipatory...",
                    key="tab6_ce_rat",
                )
                if st.button("💾 Save Claim-Element Grade / Correction", key="tab6_save_ce_btn"):
                    try:
                        save_claim_match_correction(
                            patent_id=chosen_pat_c["patent_id"],
                            element_id=chosen_m["element_id"],
                            element_text=chosen_m["element_text"],
                            automated_status=chosen_m.get("automated_status", chosen_m["status"]),
                            human_status=ce_grade,
                            reviewer_id=exp_rev_id,
                            corrected_passage=ce_pass,
                            corrected_identifier=ce_ident,
                            rationale=ce_rat,
                            query_text=bundle_live["query_used"],
                            evidence_type=chosen_m.get("evidence_type", ""),
                        )
                        apply_human_corrections_to_mappings({chosen_pat_c["patent_id"]: chosen_pat_c["claim_mappings"]})
                        st.success(f"Saved claim-element grade `{ce_grade}` for `{chosen_pat_c['patent_id']}` / `{chosen_m['element_id']}`.")
                    except Exception as exc:
                        st.error(f"Claim correction validation error: {exc}")
            else:
                st.info("No claim elements extracted for this search query.")
        else:
            st.info("Select a retrieved patent from a live search to grade individual claim-element mappings.")

    st.markdown("---")
    st.markdown("#### 3. Annotated Evaluation Summary & Export")
    export_payload, export_flat_df = build_annotated_export_payload()
    ex_sum = export_payload["summary"]
    ex_m1, ex_m2, ex_m3, ex_m4 = st.columns(4)
    ex_m1.metric("Expert Patent Reviews", f"{ex_sum['expert_patent_reviews']}", f"{ex_sum['relevant_marked_count']} Rel / {ex_sum['irrelevant_marked_count']} Irrel")
    ex_m2.metric("Claim-Element Grades", f"{ex_sum['claim_element_reviews']}", f"{ex_sum['claim_element_overrides']} overrides")
    ex_m3.metric("Benchmark Qrels", f"{ex_sum['benchmark_qrel_judgments']}", f"κ={ex_sum['cohens_kappa'] if ex_sum['cohens_kappa'] is not None else 'N/A'}")
    ex_m4.metric("Independent Reviewers", f"{len(ex_sum['independent_reviewers'])}", ", ".join(ex_sum["independent_reviewers"][:3]) or "None yet")

    if not export_flat_df.empty:
        st.dataframe(export_flat_df.tail(50), use_container_width=True, hide_index=True)

    ed1, ed2 = st.columns(2)
    with ed1:
        st.download_button(
            "📥 Export Annotated Evaluation Data (.json)",
            data=json.dumps(export_payload, indent=2),
            file_name="expert_annotated_evaluation_export.json",
            mime="application/json",
            use_container_width=True,
        )
    with ed2:
        csv_export_bytes = export_flat_df.to_csv(index=False).encode("utf-8") if not export_flat_df.empty else b"annotation_type,reviewer_id,patent_id,human_label\n"
        st.download_button(
            "📊 Export Annotated Evaluation Table (.csv)",
            data=csv_export_bytes,
            file_name="expert_annotated_evaluation_export.csv",
            mime="text/csv",
            use_container_width=True,
        )

st.markdown("---")
st.caption(
    "Hybrid AI Patent Prior-Art Retrieval Platform | "
    "Section-Aware BM25 + Sentence-Transformers + Cross-Encoder + Claim-Level Evidence Mapping."
)
