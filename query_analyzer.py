"""Intelligent Query Understanding & Patent Terminology Refinement Module.

Provides:
1. Diagnostic analysis of invention disclosures to detect vague, incomplete, or missing technical details.
2. Patent-domain synonym & alternative technical terminology suggestions (lexicon + corpus-grounded PRF).
3. Automatic construction of an improved, editable search query before prior-art retrieval.
"""

import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np

from search_engine import PATENT_STOPWORDS, patent_tokenize

# Vague or marketing terms that lack structural/technical specificity in patent search
VAGUE_TERMS = {
    "smart": "Specify the sensing, feedback, or microcontroller mechanism instead of 'smart'.",
    "intelligent": "Specify the inference algorithm, control logic, or neural architecture.",
    "efficient": "Specify what is optimized (e.g., computational complexity, thermal dissipation, power draw).",
    "improved": "Describe the concrete structural or algorithmic modification over prior implementations.",
    "novel": "Avoid 'novel' in search queries; describe distinctive physical components or steps.",
    "advanced": "Replace with specific materials, protocols, or processing stages.",
    "modern": "Replace with specific technology generation or hardware/software standard.",
    "better": "Quantify the technical advantage (latency, accuracy, energy density, throughput).",
    "fast": "Specify latency bounds, clock rate, or algorithmic complexity (e.g., O(N), sub-millisecond).",
    "automatic": "Specify the trigger condition, sensor feedback loop, or actuator control logic.",
    "automated": "Specify the closed-loop control or scheduling mechanism.",
    "solution": "Specify apparatus, composition, circuit, or computer-implemented method.",
    "thing": "Name the concrete mechanical, electrical, or software component.",
    "good": "Specify measurable performance criteria or material properties.",
    "ai-based": "Specify model family (transformer, CNN, GNN, regression) and input/output features.",
    "eco-friendly": "Specify material composition, emission reduction, or recyclability mechanism.",
}

# Patent & engineering terminology mapping (everyday/broad terms -> patent/CPC phrasing)
PATENT_TERMINOLOGY_MAP: Dict[str, List[str]] = {
    "bottle": ["drinking vessel", "fluid container", "insulated reservoir"],
    "water": ["fluid", "aqueous medium", "liquid"],
    "battery": ["electrochemical cell", "secondary lithium cell", "energy storage"],
    "charger": ["power converter", "charging circuit", "bidirectional inverter"],
    "solar": ["photovoltaic", "tandem solar cell", "light-absorbing layer"],
    "ai": ["neural network", "machine learning model", "deep learning architecture"],
    "transformer": ["self-attention network", "query-key-value projection", "sequence encoder"],
    "attention": ["multi-head attention", "cross-attention", "context representation"],
    "privacy": ["differential privacy", "calibrated noise injection", "federated learning"],
    "sensor": ["transducer", "sensing element", "detector array"],
    "camera": ["optical imaging sensor", "RGB camera", "stereoscopic vision"],
    "lidar": ["3D point cloud", "laser ranging", "solid-state LiDAR"],
    "drone": ["unmanned aerial vehicle", "UAV", "autonomous flight controller"],
    "robot": ["robotic manipulator", "automated guided vehicle", "end-effector"],
    "gripper": ["end-effector", "articulated fingers", "tactile grasp actuator"],
    "glucose": ["blood glucose", "glycemic concentration", "transcutaneous spectroscopy"],
    "medical": ["diagnostic device", "biocompatible implant", "clinical telemetry"],
    "implant": ["biocompatible microelectrode", "subcutaneous telemetry", "neural interface"],
    "mrna": ["ribonucleic acid", "lipid nanoparticle", "cellular delivery formulation"],
    "antenna": ["phased array", "beamforming transceiver", "metasurface"],
    "wireless": ["radio frequency transceiver", "telemetry link", "channel estimation"],
    "quantum": ["entangled photon", "qubit", "post-quantum lattice"],
    "encryption": ["cryptographic accelerator", "key encapsulation", "modular arithmetic"],
    "security": ["intrusion detection", "side-channel masking", "anomaly monitoring"],
    "filter": ["nanocomposite membrane", "selective sieving", "separation layer"],
    "carbon": ["carbon dioxide capture", "amine sorbent", "desorption contactor"],
    "turbine": ["rotor blade", "aerodynamic load control", "turbomachinery"],
    "compressor": ["centrifugal turbo-compressor", "active magnetic bearing", "impeller"],
    "app": ["mobile client application", "user interface telemetry", "remote dashboard"],
    "phone": ["mobile computing device", "handheld transceiver", "wireless terminal"],
    "monitor": ["diagnostic monitoring unit", "telemetry analyzer", "real-time detector"],
    "car": ["autonomous vehicle", "electric vehicle", "onboard perception system"],
    "vehicle": ["autonomous navigation platform", "traction battery system", "vehicle-to-grid"],
    "chip": ["integrated circuit", "hardware accelerator", "semiconductor die"],
    "memory": ["non-volatile crossbar", "resistive RAM", "memory blocks"],
}

MECHANISM_INDICATORS = {
    "comprising", "configured", "coupled", "connected", "routing", "fusing", "modulating",
    "computing", "measuring", "detecting", "transmitting", "synthesizing", "projecting",
    "quantizing", "encapsulating", "suppressing", "compensating", "executing", "generating",
}

MATERIAL_COMPONENT_INDICATORS = {
    "layer", "electrode", "anode", "cathode", "electrolyte", "membrane", "circuit", "processor",
    "array", "transducer", "spectrometer", "inverter", "polymer", "ceramic", "silicon",
    "graphene", "nanowire", "lipid", "antenna", "accelerator", "microcontroller", "laser",
}


def analyze_invention_query(
    title: str = "",
    abstract: str = "",
    description: str = "",
    claims: str = "",
    search_engine=None,
    max_prf_terms: int = 4,
) -> Dict:
    """Analyze an invention description for vagueness, missing info, and terminology upgrades."""
    parts = [p.strip() for p in (title, abstract, description, claims) if p and p.strip()]
    combined_text = ". ".join(parts)
    if not combined_text:
        return {
            "original_query": "",
            "quality_score": 0,
            "vague_terms": [],
            "missing_aspects": ["No invention title, abstract, description, or claims provided."],
            "alternative_terms": [],
            "suggested_query": "",
            "token_count": 0,
        }

    raw_words = re.findall(r"\b[a-zA-Z0-9_\-]+\b", combined_text.lower())
    tech_tokens = patent_tokenize(combined_text)
    unique_tech = set(tech_tokens)

    # 1. Identify vague terms
    vague_found = []
    seen_vague = set()
    for w in raw_words:
        if w in VAGUE_TERMS and w not in seen_vague:
            seen_vague.add(w)
            vague_found.append({"term": w, "recommendation": VAGUE_TERMS[w]})

    # 2. Identify incomplete or missing technical facets
    missing_aspects: List[str] = []
    if len(unique_tech) < 12:
        missing_aspects.append(
            f"Low technical term density ({len(unique_tech)} unique technical terms). "
            "Add concrete structural components, materials, or algorithmic steps."
        )
    if not str(claims or "").strip():
        missing_aspects.append(
            "No independent claim limitations provided; adding claim-style 'comprising...' elements improves claim alignment."
        )
    if not str(description or "").strip() and len(str(abstract or "").split()) < 30:
        missing_aspects.append(
            "Detailed technical description is absent or brief; elaborate on subsystem interactions and operating conditions."
        )
    if not unique_tech.intersection(MECHANISM_INDICATORS):
        missing_aspects.append(
            "Operational mechanism unclear (missing action/functional verbs like measuring, routing, modulating, suppressing)."
        )
    if not unique_tech.intersection(MATERIAL_COMPONENT_INDICATORS):
        missing_aspects.append(
            "Hardware/material or structural component types are under-specified (e.g., circuit, layer, electrode, processor, membrane)."
        )
    if not re.search(r"\d+", combined_text):
        missing_aspects.append(
            "No quantitative parameters detected (e.g., bit-width, frequency, thickness, bandgap, complexity, temperature)."
        )

    # 3. Suggest alternative technical terminology from Patent Lexicon
    alternative_terms: List[Dict] = []
    expansion_candidates: List[str] = []
    matched_lex_keys = set()

    for w in raw_words:
        if w in PATENT_TERMINOLOGY_MAP and w not in matched_lex_keys:
            matched_lex_keys.add(w)
            alts = [
                alt for alt in PATENT_TERMINOLOGY_MAP[w]
                if alt.lower() not in combined_text.lower()
            ]
            if alts:
                alternative_terms.append({
                    "source_term": w,
                    "alternatives": alts,
                    "origin": "Patent Lexicon",
                })
                expansion_candidates.append(alts[0])

    # 4. Corpus-grounded Pseudo-Relevance Feedback (PRF) term suggestions
    if search_engine is not None and len(getattr(search_engine, "patents", [])) > 0:
        try:
            prf_df, _ = search_engine.search(
                combined_text,
                top_k=min(3, len(search_engine.patents)),
                mode="semantic_only",
                retrieval_scope="whole_document",
            )
            if not prf_df.empty:
                term_counts: Counter = Counter()
                for doc_txt in prf_df["text"]:
                    doc_toks = set(patent_tokenize(doc_txt)) - unique_tech
                    for t in doc_toks:
                        if len(t) >= 4:
                            term_counts[t] += 1
                # Keep terms appearing in >=2 of top-3 semantic neighbors
                prf_terms = [t for t, cnt in term_counts.most_common(12) if cnt >= 2][:max_prf_terms]
                if not prf_terms:
                    prf_terms = [t for t, _ in term_counts.most_common(max_prf_terms)]
                if prf_terms:
                    alternative_terms.append({
                        "source_term": "Corpus Co-Occurrence",
                        "alternatives": prf_terms,
                        "origin": "Corpus Semantic Neighbors (PRF)",
                    })
                    expansion_candidates.extend(prf_terms[:3])
        except Exception:
            pass

    # 5. Build clean improved search query
    dedup_exp: List[str] = []
    seen_exp = set()
    for term in expansion_candidates:
        tl = term.lower().strip()
        if tl and tl not in seen_exp and tl not in combined_text.lower():
            seen_exp.add(tl)
            dedup_exp.append(term)
        if len(dedup_exp) >= 6:
            break

    if dedup_exp:
        suggested_query = f"{combined_text}. Related patent terms: {', '.join(dedup_exp)}"
    else:
        suggested_query = combined_text

    # Heuristic specificity score (0-100)
    score = 45
    score += min(25, len(unique_tech))
    score += 10 if str(claims or "").strip() else 0
    score += 10 if unique_tech.intersection(MECHANISM_INDICATORS) else 0
    score += 5 if unique_tech.intersection(MATERIAL_COMPONENT_INDICATORS) else 0
    score += 5 if re.search(r"\d+", combined_text) else 0
    score -= min(20, len(vague_found) * 5)
    quality_score = int(np.clip(score, 10, 100))

    return {
        "original_query": combined_text,
        "quality_score": quality_score,
        "vague_terms": vague_found,
        "missing_aspects": missing_aspects,
        "alternative_terms": alternative_terms,
        "suggested_query": suggested_query,
        "expansion_terms": dedup_exp,
        "token_count": len(unique_tech),
    }


def refine_query_for_benchmark(
    query_str: str,
    search_engine=None,
    max_lexicon_terms: int = 3,
    max_prf_terms: int = 3,
) -> str:
    """Deterministically refine a benchmark query using patent terminology + unsupervised PRF."""
    analysis = analyze_invention_query(
        abstract=query_str,
        search_engine=search_engine,
        max_prf_terms=max_prf_terms,
    )
    lex_terms: List[str] = []
    prf_terms: List[str] = []
    for item in analysis.get("alternative_terms", []):
        if item["origin"] == "Patent Lexicon":
            lex_terms.extend(item["alternatives"][:1])
        else:
            prf_terms.extend(item["alternatives"][:max_prf_terms])

    selected = []
    for t in lex_terms[:max_lexicon_terms] + prf_terms[:max_prf_terms]:
        if t.lower() not in query_str.lower() and t not in selected:
            selected.append(t)

    if not selected:
        return query_str
    return f"{query_str.strip()} {' '.join(selected)}"
