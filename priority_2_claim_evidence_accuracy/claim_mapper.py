"""Claim-Level Evidence Mapping & Explainable Prior-Art Retrieval Module.

Provides:
1. Extraction of atomic technical elements from an invention disclosure (title, abstract, description, claims).
2. Batched semantic + lexical element-to-passage matching against retrieved patents' claims, descriptions, and abstracts.
3. Classification into Exact, Partial, and Missing evidence matches with supporting passages & citations.
4. Per-patent retrieval explanations (scores, matched keywords, section contributions, and reasons).

Note: Outputs represent algorithmic textual/semantic evidence indicators only and NEVER a legal
determination of patent novelty or patentability.
"""

from datetime import datetime, timezone
import json
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedKFold

from search_engine import PATENT_SECTIONS, patent_tokenize

LEGAL_DISCLAIMER = (
    "Similarity alone cannot establish legal anticipation (35 U.S.C. § 102), obviousness (35 U.S.C. § 103), "
    "or patentability under EPC Art. 54/56. Automated evidence mapping reflects algorithmic lexical and semantic "
    "indicators only and requires independent patent-counsel review."
)

VALID_CLAIM_LABELS = ("Missing", "Partial", "Exact")
DEFAULT_CLAIM_CORRECTIONS_PATH = "data/human_claim_match_corrections.jsonl"
RESERVED_CLAIM_REVIEWER_IDS = (
    "",
    "curated_baseline_annotator",
    "programmatic",
    "synthetic",
    "benchmark_script",
    "auto",
)

_DEPENDENT_CLAIM_RE = re.compile(
    r"\b(?:of|according\s+to|as\s+(?:claimed|recited|defined|set\s+forth)\s+in)\s+claims?\s+(\d+)",
    re.IGNORECASE,
)


def _split_clauses(text: str) -> List[str]:
    """Split patent or invention text into clean atomic clauses/sentences."""
    if not text or not str(text).strip():
        return []
    raw = str(text).strip()
    # Normalize claim numbering and structural delimiters
    normalized = re.sub(r"\bcomprising\s*:\s*", "; ", raw, flags=re.IGNORECASE)
    normalized = re.sub(r"\bwherein\b", "; wherein", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\s*;\s*", "\n", normalized)
    normalized = re.sub(r"(?<=[.!?])\s+(?=[A-Z0-9])", "\n", normalized)
    normalized = re.sub(r",\s+and\s+(?=[a-z])", "\n", normalized, flags=re.IGNORECASE)

    clauses: List[str] = []
    for line in normalized.split("\n"):
        cleaned = re.sub(r"^\s*(?:\d+\.|[a-z]\)|\(\d+\))\s*", "", line).strip(" .;,:-")
        if not cleaned:
            continue
        toks = patent_tokenize(cleaned)
        if len(toks) >= 2 and len(cleaned) >= 12:
            clauses.append(cleaned)
    return clauses


def parse_claim_limitations(claims_text: str) -> List[Dict]:
    """Segment patent claims into numbered claims, separating independent vs dependent claim limitations."""
    raw = str(claims_text or "").strip()
    if not raw:
        return []

    # Split into individual numbered claims (e.g. '1. An apparatus...' or 'Claim 1: ...')
    claim_header_re = re.compile(r"(?:^|\n|\s)(?:Claim\s+)?(\d+)\s*[.:]\s+(?=[A-Z])")
    matches = list(claim_header_re.finditer(raw))
    claim_blocks: List[Tuple[int, str, int]] = []
    if matches:
        for idx, m in enumerate(matches):
            c_num = int(m.group(1))
            start = m.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
            block_txt = raw[m.end():end].strip()
            if block_txt:
                claim_blocks.append((c_num, block_txt, m.end()))
    else:
        claim_blocks.append((1, raw, 0))

    parsed: List[Dict] = []
    for c_num, block_txt, block_offset in claim_blocks:
        dep_match = _DEPENDENT_CLAIM_RE.search(block_txt)
        is_dependent = dep_match is not None
        parent_ref = int(dep_match.group(1)) if dep_match else None
        claim_type = "dependent" if is_dependent else "independent"

        # Split claim into preamble + individual limitations while preserving exact substring offsets
        body_norm = re.sub(r"\bcomprising\s*:\s*", "; ", block_txt, flags=re.IGNORECASE)
        body_norm = re.sub(r"\bwherein\b", "; wherein", body_norm, flags=re.IGNORECASE)
        body_norm = re.sub(r"\(\s*([a-z]|[ivx]+)\s*\)\s*", "; ", body_norm, flags=re.IGNORECASE)
        raw_parts = [p.strip(" .;,:-") for p in re.split(r"\s*;\s*|\n+", body_norm) if p.strip(" .;,:-")]

        lim_idx = 0
        search_cursor = 0
        for part in raw_parts:
            toks = patent_tokenize(part)
            if len(toks) < 2 and len(part) < 12:
                continue
            lim_idx += 1
            # Locate exact verbatim substring in raw claim text when possible
            pos = raw.find(part, block_offset + search_cursor)
            if pos == -1:
                pos = raw.find(part)
            char_start = pos if pos >= 0 else block_offset
            char_end = char_start + len(part) if pos >= 0 else block_offset + len(part)
            if pos >= 0:
                search_cursor = max(search_cursor, (pos - block_offset) + len(part))

            parsed.append({
                "claim_number": c_num,
                "claim_id": f"Claim {c_num}",
                "claim_type": claim_type,
                "is_independent_limitation": not is_dependent,
                "parent_claim_ref": parent_ref,
                "limitation_index": lim_idx,
                "limitation_id": f"C{c_num}-L{lim_idx}",
                "text": part,
                "char_start": int(char_start),
                "char_end": int(char_end),
            })

    return parsed


def extract_invention_elements(
    title: str = "",
    abstract: str = "",
    description: str = "",
    claims: str = "",
    max_elements: int = 10,
    include_dependent_claims: bool = False,
) -> List[Dict]:
    """Extract technical limitations from an invention disclosure, separating independent claim limitations first."""
    elements: List[Dict] = []
    seen_token_sigs: List[set] = []

    def _add_candidate(
        clause: str,
        src_name: str,
        claim_number: Optional[int] = None,
        claim_type: str = "non_claim",
        limitation_id: str = "",
        parent_claim_ref: Optional[int] = None,
    ) -> bool:
        toks = set(patent_tokenize(clause))
        if not toks:
            return False
        for sig in seen_token_sigs:
            union = len(toks | sig)
            if union > 0 and (len(toks & sig) / union) >= 0.78:
                return False
        seen_token_sigs.append(toks)
        elements.append({
            "element_id": f"E{len(elements) + 1}",
            "text": clause,
            "source": src_name,
            "claim_number": claim_number,
            "claim_type": claim_type,
            "is_independent_limitation": claim_type == "independent",
            "limitation_id": limitation_id,
            "parent_claim_ref": parent_claim_ref,
            "tokens": sorted(toks),
        })
        return True

    # 1. Prioritize independent claim limitations before dependent claims or prose sections
    parsed_claims = parse_claim_limitations(claims)
    independent_lims = [c for c in parsed_claims if c["claim_type"] == "independent"]
    dependent_lims = [c for c in parsed_claims if c["claim_type"] == "dependent"]

    for lim in independent_lims:
        _add_candidate(
            lim["text"],
            "Independent Claim",
            claim_number=lim["claim_number"],
            claim_type="independent",
            limitation_id=lim["limitation_id"],
        )
        if len(elements) >= max_elements:
            return elements

    if include_dependent_claims:
        for lim in dependent_lims:
            _add_candidate(
                lim["text"],
                f"Dependent Claim (ref Claim {lim['parent_claim_ref']})",
                claim_number=lim["claim_number"],
                claim_type="dependent",
                limitation_id=lim["limitation_id"],
                parent_claim_ref=lim["parent_claim_ref"],
            )
            if len(elements) >= max_elements:
                return elements

    for src_name, src_text in [("Abstract", abstract), ("Description", description), ("Title", title)]:
        clauses = _split_clauses(src_text)
        if src_name == "Title" and not clauses and str(src_text).strip():
            clauses = [str(src_text).strip()]
        for clause in clauses:
            _add_candidate(clause, src_name, claim_type="non_claim")
            if len(elements) >= max_elements:
                return elements

    return elements


def split_patent_passages(patent_row: Dict) -> List[Dict]:
    """Extract exact verbatim passages with recorded claim_id and paragraph_id identifiers."""
    passages: List[Dict] = []
    patent_id = str(patent_row.get("patent_id", "UNKNOWN"))
    source_url = str(patent_row.get("source_url", ""))

    # 1. Claims section: preserve claim_number, claim_type, limitation_id, and exact spans
    raw_claims = str(patent_row.get("claims", "") or "")
    parsed_claims = parse_claim_limitations(raw_claims)
    if parsed_claims:
        for idx, lim in enumerate(parsed_claims):
            toks = set(patent_tokenize(lim["text"]))
            if not toks:
                continue
            cid_label = f"{lim['claim_id']} (Lim. {lim['limitation_index']}, {lim['claim_type']})"
            passages.append({
                "patent_id": patent_id,
                "section": "Claims",
                "passage_idx": idx,
                "claim_id": lim["claim_id"],
                "claim_number": lim["claim_number"],
                "claim_type": lim["claim_type"],
                "limitation_id": lim["limitation_id"],
                "paragraph_id": "",
                "identifier": cid_label,
                "char_start": lim["char_start"],
                "char_end": lim["char_end"],
                "text": lim["text"],
                "tokens": toks,
                "source_url": source_url,
            })

    # 2. Description section: detect USPTO/EPO [0001] paragraph markers or sequential Para IDs
    raw_desc = str(patent_row.get("description", "") or "")
    if raw_desc.strip():
        para_re = re.compile(r"(\[\d{4}\]|¶\s*\d+)")
        para_matches = list(para_re.finditer(raw_desc))
        para_blocks: List[Tuple[str, str, int]] = []
        if para_matches:
            for i_m, m in enumerate(para_matches):
                p_id = re.sub(r"\s+", "", m.group(1))
                start = m.end()
                end = para_matches[i_m + 1].start() if i_m + 1 < len(para_matches) else len(raw_desc)
                blk = raw_desc[start:end].strip()
                if blk:
                    para_blocks.append((p_id, blk, start))
        else:
            raw_paras = [p.strip() for p in re.split(r"\n{2,}", raw_desc) if p.strip()]
            cursor = 0
            for i_p, blk in enumerate(raw_paras, start=1):
                pos = raw_desc.find(blk, cursor)
                if pos >= 0:
                    cursor = pos + len(blk)
                para_blocks.append((f"[Para {i_p}]", blk, max(0, pos)))

        d_idx = 0
        for p_id, blk_txt, blk_off in para_blocks:
            clauses = _split_clauses(blk_txt) or [blk_txt]
            for cl in clauses:
                toks = set(patent_tokenize(cl))
                if not toks:
                    continue
                pos = raw_desc.find(cl, blk_off)
                c_start = pos if pos >= 0 else blk_off
                c_end = c_start + len(cl)
                passages.append({
                    "patent_id": patent_id,
                    "section": "Description",
                    "passage_idx": d_idx,
                    "claim_id": "",
                    "claim_number": None,
                    "claim_type": "",
                    "limitation_id": "",
                    "paragraph_id": p_id,
                    "identifier": f"Description {p_id}",
                    "char_start": int(c_start),
                    "char_end": int(c_end),
                    "text": cl,
                    "tokens": toks,
                    "source_url": source_url,
                })
                d_idx += 1

    # 3. Abstract and Title
    for sec_label, col_name in [("Abstract", "abstract"), ("Title", "title")]:
        sec_text = str(patent_row.get(col_name, "") or "").strip()
        if not sec_text:
            continue
        clauses = _split_clauses(sec_text) or [sec_text]
        for idx, cl in enumerate(clauses):
            toks = set(patent_tokenize(cl))
            if not toks:
                continue
            pos = sec_text.find(cl)
            c_start = max(0, pos)
            p_id = f"{sec_label} #{idx + 1}"
            passages.append({
                "patent_id": patent_id,
                "section": sec_label,
                "passage_idx": idx,
                "claim_id": "",
                "claim_number": None,
                "claim_type": "",
                "limitation_id": "",
                "paragraph_id": p_id,
                "identifier": p_id,
                "char_start": int(c_start),
                "char_end": int(c_start + len(cl)),
                "text": cl,
                "tokens": toks,
                "source_url": source_url,
            })

    return passages


def compute_direct_textual_evidence(
    element_text: str,
    passage_text: str,
    semantic_sim: float = 0.0,
) -> Dict:
    """Explicitly distinguish direct verbatim/textual disclosure from pure semantic similarity."""
    e_toks = patent_tokenize(element_text)
    p_toks = patent_tokenize(passage_text)
    e_set = set(e_toks)
    p_set = set(p_toks)
    matched_terms = sorted(e_set.intersection(p_set))
    exact_overlap = len(matched_terms) / max(1, len(e_set))

    # Detect contiguous multi-token exact phrases (2-grams / 3-grams)
    exact_phrases: List[str] = []
    if len(e_toks) >= 2 and len(p_toks) >= 2:
        p_bigrams = {" ".join(p_toks[i:i + 2]) for i in range(len(p_toks) - 1)}
        for i in range(len(e_toks) - 1):
            bg = " ".join(e_toks[i:i + 2])
            if bg in p_bigrams and bg not in exact_phrases:
                exact_phrases.append(bg)

    direct_textual_score = round(min(1.0, 0.75 * exact_overlap + 0.25 * min(1.0, len(exact_phrases) / 2.0)), 4)
    has_direct = exact_overlap >= 0.25 or len(exact_phrases) >= 1

    if has_direct and semantic_sim >= 0.48:
        ev_type = "Direct Textual + Semantic"
    elif has_direct:
        ev_type = "Direct Textual Only"
    elif semantic_sim >= 0.26:
        ev_type = "Semantic Similarity Only (No Direct Textual Match)"
    else:
        ev_type = "No Supporting Evidence"

    return {
        "evidence_type": ev_type,
        "has_direct_textual_evidence": bool(has_direct),
        "direct_textual_score": direct_textual_score,
        "exact_phrase_matches": exact_phrases[:6],
        "matched_terms": matched_terms,
        "exact_token_overlap": round(float(exact_overlap), 4),
    }


def classify_element_match(
    semantic_sim: float,
    keyword_overlap: float,
    exact_sem: float = 0.64,
    exact_kw: float = 0.35,
    partial_sem: float = 0.26,
    partial_kw: float = 0.12,
) -> str:
    """Classify an element-to-passage comparison into Exact, Partial, or Missing (heuristic indicator only)."""
    if (semantic_sim >= exact_sem and keyword_overlap >= exact_kw) or (keyword_overlap >= 0.70 and semantic_sim >= 0.48):
        return "Exact"
    if semantic_sim >= partial_sem or keyword_overlap >= partial_kw:
        return "Partial"
    return "Missing"


def compute_expected_calibration_error(y_true_bin: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over probability bins."""
    if len(y_true_bin) == 0:
        return 0.0
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_bin)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if np.any(mask):
            acc = float(np.mean(y_true_bin[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return round(float(ece), 4)


def evaluate_claim_thresholds(
    labeled_examples: List[Dict],
    exact_sem: float = 0.64,
    exact_kw: float = 0.35,
    partial_sem: float = 0.26,
    partial_kw: float = 0.12,
) -> Dict:
    """Evaluate fixed claim-match thresholds against manually labeled element-passage examples."""
    if not labeled_examples:
        raise ValueError("labeled_examples must be non-empty.")

    y_true: List[str] = []
    y_pred: List[str] = []
    for ex in labeled_examples:
        lbl = str(ex.get("label", "")).strip().title()
        if lbl not in VALID_CLAIM_LABELS:
            raise ValueError(f"Invalid label '{lbl}'. Expected one of {VALID_CLAIM_LABELS}.")
        sem = float(ex["semantic_similarity"])
        kw = float(ex["keyword_overlap"])
        y_true.append(lbl)
        y_pred.append(
            classify_element_match(
                sem, kw, exact_sem=exact_sem, exact_kw=exact_kw, partial_sem=partial_sem, partial_kw=partial_kw
            )
        )

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(VALID_CLAIM_LABELS), average="macro", zero_division=0))
    prec, rec, f1s, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(VALID_CLAIM_LABELS), zero_division=0
    )
    per_class = {
        lbl: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1s[i]), 4),
            "support": int(sup[i]),
        }
        for i, lbl in enumerate(VALID_CLAIM_LABELS)
    }
    return {
        "n_examples": len(y_true),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "thresholds": {
            "exact_sem": exact_sem,
            "exact_kw": exact_kw,
            "partial_sem": partial_sem,
            "partial_kw": partial_kw,
        },
    }


def load_claim_validation_dataset(
    dataset_path: str = "data/claim_mapping_validation_dataset.json",
) -> List[Dict]:
    """Load manually annotated (element_text, passage_text, label) claim-mapping validation pairs."""
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Claim validation dataset not found at: {dataset_path}")
    with open(dataset_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    examples = payload.get("examples", [])
    if not examples:
        raise ValueError(f"No examples found in claim validation dataset: {dataset_path}")
    return examples


def load_claim_validation_metadata(
    dataset_path: str = "data/claim_mapping_validation_dataset.json",
) -> Dict:
    """Read provenance metadata from a claim-mapping validation dataset JSON file."""
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Claim validation dataset not found at: {dataset_path}")
    with open(dataset_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return {
        "dataset_path": dataset_path,
        "dataset_name": payload.get("dataset_name", os.path.basename(dataset_path)),
        "version": str(payload.get("version", "1.0")),
        "evidence_origin": payload.get("evidence_origin", "INTERNAL_CURATED_VALIDATION_SET"),
        "independently_human_reviewed": bool(payload.get("independently_human_reviewed", False)),
        "review_status": payload.get("review_status", "curated_pending_independent_review"),
        "provenance_note": payload.get("provenance_note", ""),
        "n_examples": len(payload.get("examples", [])),
    }


def _patent_stem(tok: str) -> str:
    """Lightweight deterministic root normalization for patent technical terms."""
    w = str(tok or "").lower().strip("-")
    if len(w) <= 4:
        return w
    for suf in ("izations", "ization", "ically", "ations", "ation", "ments", "ment", "ities", "ity", "ing", "ied", "ies", "es", "ed", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[:-len(suf)]
    return w


def compute_technical_element_overlap(element_text: str, passage_text: str) -> Tuple[float, float, List[str]]:
    """Compute exact token overlap and root-normalized technical overlap between element & passage."""
    e_raw = patent_tokenize(element_text)
    p_raw = patent_tokenize(passage_text)
    e_expanded = set(e_raw)
    p_expanded = set(p_raw)
    for t in e_raw:
        if "-" in t:
            e_expanded.update(part for part in t.split("-") if len(part) >= 3)
    for t in p_raw:
        if "-" in t:
            p_expanded.update(part for part in t.split("-") if len(part) >= 3)

    matched_exact = sorted(e_expanded.intersection(p_expanded))
    exact_overlap = len(matched_exact) / max(1, len(e_expanded))

    e_stems = {_patent_stem(t) for t in e_expanded}
    p_stems = {_patent_stem(t) for t in p_expanded}
    matched_stems = e_stems.intersection(p_stems)
    tech_overlap = len(matched_stems) / max(1, len(e_stems))
    return float(exact_overlap), float(tech_overlap), matched_exact


def split_claim_dataset_leak_free(
    examples: List[Dict],
    test_size: float = 0.4,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict], Dict]:
    """Split claim-mapping examples strictly by normalized element_text group (zero element leakage)."""
    groups = [str(ex.get("element_text", "")).strip().lower() for ex in examples]
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_idx, te_idx = next(gss.split(examples, groups=groups))
    train_ex = [examples[i] for i in tr_idx]
    test_ex = [examples[i] for i in te_idx]

    tr_elems = {str(e.get("element_text", "")).strip().lower() for e in train_ex}
    te_elems = {str(e.get("element_text", "")).strip().lower() for e in test_ex}
    overlap = len(tr_elems.intersection(te_elems))
    if overlap > 0:
        raise RuntimeError(f"Element leakage detected across train/test split: {overlap} shared elements.")

    audit = {
        "n_train": len(train_ex),
        "n_test": len(test_ex),
        "train_unique_elements": len(tr_elems),
        "test_unique_elements": len(te_elems),
        "shared_element_leakage": overlap,
    }
    return train_ex, test_ex, audit


def score_claim_validation_pairs(
    examples: List[Dict],
    model,
    exact_sem: float = 0.64,
    exact_kw: float = 0.35,
    partial_sem: float = 0.26,
    partial_kw: float = 0.12,
    use_technical_stemming: bool = True,
) -> List[Dict]:
    """Compute real semantic_similarity and keyword/technical overlap for (element_text, passage_text) pairs."""
    if not examples:
        return []
    elem_texts = [str(ex["element_text"]) for ex in examples]
    pass_texts = [str(ex["passage_text"]) for ex in examples]
    elem_embs = np.asarray(model.encode(elem_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False))
    pass_embs = np.asarray(model.encode(pass_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False))
    cos_sims = np.clip(np.sum(elem_embs * pass_embs, axis=1), 0.0, 1.0)

    scored: List[Dict] = []
    for idx, ex in enumerate(examples):
        exact_kw_ov, tech_kw_ov, matched = compute_technical_element_overlap(
            ex["element_text"], ex["passage_text"]
        )
        kw_overlap = tech_kw_ov if use_technical_stemming else exact_kw_ov
        sem_sim = float(cos_sims[idx])
        pred = classify_element_match(
            sem_sim, kw_overlap, exact_sem=exact_sem, exact_kw=exact_kw, partial_sem=partial_sem, partial_kw=partial_kw
        )
        gold = str(ex["label"]).strip().title()
        if gold not in VALID_CLAIM_LABELS:
            raise ValueError(f"Invalid gold label '{gold}' in example {ex.get('pair_id', idx)}.")
        scored.append({
            "pair_id": ex.get("pair_id", f"P{idx + 1}"),
            "domain": ex.get("domain", ""),
            "section": ex.get("section", ""),
            "element_text": ex["element_text"],
            "passage_text": ex["passage_text"],
            "semantic_similarity": round(sem_sim, 4),
            "keyword_overlap": round(kw_overlap, 4),
            "exact_keyword_overlap": round(exact_kw_ov, 4),
            "label": gold,
            "predicted_label": pred,
            "is_correct": pred == gold,
            "matched_terms": matched,
            "rationale": ex.get("rationale", ""),
        })
    return scored


def evaluate_alternative_thresholds(
    dataset_path_or_examples,
    model,
    test_size: float = 0.4,
    seed: int = 42,
) -> Dict:
    """Evaluate alternative Exact/Partial/Missing threshold presets & calibrator without element leakage."""
    examples = (
        load_claim_validation_dataset(dataset_path_or_examples)
        if isinstance(dataset_path_or_examples, str)
        else list(dataset_path_or_examples)
    )
    train_raw, test_raw, split_audit = split_claim_dataset_leak_free(examples, test_size=test_size, seed=seed)
    train_scored = score_claim_validation_pairs(train_raw, model, use_technical_stemming=True)
    test_scored = score_claim_validation_pairs(test_raw, model, use_technical_stemming=True)

    presets = [
        ("Legacy Heuristic (0.66/0.38, 0.42/0.22)", 0.66, 0.38, 0.42, 0.22),
        ("Moderate Partial (0.65/0.36, 0.32/0.15)", 0.65, 0.36, 0.32, 0.15),
        ("Balanced Partial-Recall (0.64/0.35, 0.26/0.12)", 0.64, 0.35, 0.26, 0.12),
        ("High Partial-Recall (0.62/0.32, 0.22/0.10)", 0.62, 0.32, 0.22, 0.10),
    ]

    def _eval_subset(scored_rows: List[Dict], es: float, ek: float, ps: float, pk: float) -> Dict:
        yt = [r["label"] for r in scored_rows]
        yp = [
            classify_element_match(r["semantic_similarity"], r["keyword_overlap"], es, ek, ps, pk)
            for r in scored_rows
        ]
        acc = float(accuracy_score(yt, yp))
        mf1 = float(f1_score(yt, yp, labels=list(VALID_CLAIM_LABELS), average="macro", zero_division=0))
        p, r, f1s, _ = precision_recall_fscore_support(yt, yp, labels=list(VALID_CLAIM_LABELS), zero_division=0)
        # VALID_CLAIM_LABELS = ("Missing", "Partial", "Exact")
        return {
            "accuracy": round(acc, 4),
            "macro_f1": round(mf1, 4),
            "missing_f1": round(float(f1s[0]), 4),
            "partial_precision": round(float(p[1]), 4),
            "partial_recall": round(float(r[1]), 4),
            "partial_f1": round(float(f1s[1]), 4),
            "exact_f1": round(float(f1s[2]), 4),
        }

    comparison_rows: List[Dict] = []
    best_train_preset = None
    best_train_score = -1.0

    for name, es, ek, ps, pk in presets:
        tr_m = _eval_subset(train_scored, es, ek, ps, pk)
        te_m = _eval_subset(test_scored, es, ek, ps, pk)
        if tr_m["macro_f1"] > best_train_score:
            best_train_score = tr_m["macro_f1"]
            best_train_preset = {"name": name, "exact_sem": es, "exact_kw": ek, "partial_sem": ps, "partial_kw": pk}
        comparison_rows.append({
            "Strategy": name,
            "Train_Acc": tr_m["accuracy"],
            "Train_Macro_F1": tr_m["macro_f1"],
            "Train_Partial_Recall": tr_m["partial_recall"],
            "Test_Acc": te_m["accuracy"],
            "Test_Macro_F1": te_m["macro_f1"],
            "Test_Partial_Precision": te_m["partial_precision"],
            "Test_Partial_Recall": te_m["partial_recall"],
            "Test_Partial_F1": te_m["partial_f1"],
            "Test_Exact_F1": te_m["exact_f1"],
            "Test_Missing_F1": te_m["missing_f1"],
        })

    # Fit ClaimConfidenceCalibrator strictly on Train split and evaluate on unseen Test split
    cal = ClaimConfidenceCalibrator()
    cal.fit(train_scored, eval_examples=test_scored)
    test_yt = [r["label"] for r in test_scored]
    test_cal_yp = []
    for r in test_scored:
        out = cal.predict_confidence(r["semantic_similarity"], r["keyword_overlap"])
        c_probs = out.get("class_probabilities") or {}
        test_cal_yp.append(max(c_probs, key=c_probs.get) if c_probs else "Partial")
    cp, cr, cf1, _ = precision_recall_fscore_support(
        test_yt, test_cal_yp, labels=list(VALID_CLAIM_LABELS), zero_division=0
    )
    comparison_rows.append({
        "Strategy": "Leak-Free Calibrated Logistic Model",
        "Train_Acc": None,
        "Train_Macro_F1": None,
        "Train_Partial_Recall": None,
        "Test_Acc": round(float(accuracy_score(test_yt, test_cal_yp)), 4),
        "Test_Macro_F1": round(float(f1_score(test_yt, test_cal_yp, labels=list(VALID_CLAIM_LABELS), average="macro", zero_division=0)), 4),
        "Test_Partial_Precision": round(float(cp[1]), 4),
        "Test_Partial_Recall": round(float(cr[1]), 4),
        "Test_Partial_F1": round(float(cf1[1]), 4),
        "Test_Exact_F1": round(float(cf1[2]), 4),
        "Test_Missing_F1": round(float(cf1[0]), 4),
    })

    return {
        "split_audit": split_audit,
        "selected_train_preset": best_train_preset,
        "test_calibrator_brier": cal.calibration_metrics.get("brier_score"),
        "test_calibrator_ece": cal.calibration_metrics.get("ece"),
        "threshold_comparison": comparison_rows,
    }


def evaluate_claim_mapping_pipeline(
    dataset_path_or_examples,
    model,
    exact_sem: float = 0.64,
    exact_kw: float = 0.35,
    partial_sem: float = 0.26,
    partial_kw: float = 0.12,
    n_cv_folds: int = 5,
    seed: int = 42,
) -> Dict:
    """Evaluate Exact/Partial/Missing claim mapping end-to-end with confusion matrix and CV calibration."""
    examples = (
        load_claim_validation_dataset(dataset_path_or_examples)
        if isinstance(dataset_path_or_examples, str)
        else list(dataset_path_or_examples)
    )
    scored = score_claim_validation_pairs(
        examples,
        model,
        exact_sem=exact_sem,
        exact_kw=exact_kw,
        partial_sem=partial_sem,
        partial_kw=partial_kw,
    )

    y_true = [r["label"] for r in scored]
    y_pred = [r["predicted_label"] for r in scored]
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(VALID_CLAIM_LABELS), average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=list(VALID_CLAIM_LABELS), average="weighted", zero_division=0))
    prec, rec, f1s, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(VALID_CLAIM_LABELS), zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(VALID_CLAIM_LABELS))

    per_class = {
        lbl: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1s[i]), 4),
            "support": int(sup[i]),
        }
        for i, lbl in enumerate(VALID_CLAIM_LABELS)
    }

    # Out-of-fold cross-validated calibration evaluation grouped by element_text (zero element leakage)
    cv_summary = {"n_folds": 0, "cv_type": "GroupKFold_by_element_text", "oof_brier_score": None, "oof_ece": None, "oof_calibrator_accuracy": None}
    groups = [str(r.get("element_text", "")).strip().lower() for r in scored]
    n_unique_groups = len(set(groups))
    k_folds = min(n_cv_folds, n_unique_groups)
    if k_folds >= 2 and len(scored) >= 10:
        gkf = GroupKFold(n_splits=k_folds)
        oof_probs = np.zeros(len(scored), dtype=np.float64)
        oof_bin_true = np.array([1 if lbl in ("Exact", "Partial") else 0 for lbl in y_true], dtype=np.int32)
        oof_multi_preds = [""] * len(scored)
        for tr_idx, va_idx in gkf.split(scored, y_true, groups=groups):
            tr_ex = [scored[i] for i in tr_idx]
            cal = ClaimConfidenceCalibrator()
            cal.fit(tr_ex)
            for vi in va_idx:
                row = scored[vi]
                out = cal.predict_confidence(row["semantic_similarity"], row["keyword_overlap"])
                oof_probs[vi] = float(out["calibrated_confidence"])
                c_probs = out.get("class_probabilities") or {}
                if c_probs:
                    oof_multi_preds[vi] = max(c_probs, key=c_probs.get)
        oof_acc = (
            round(float(accuracy_score(y_true, oof_multi_preds)), 4)
            if all(oof_multi_preds)
            else None
        )
        cv_summary = {
            "n_folds": int(k_folds),
            "cv_type": "GroupKFold_by_element_text",
            "oof_brier_score": round(float(brier_score_loss(oof_bin_true, oof_probs)), 4),
            "oof_ece": compute_expected_calibration_error(oof_bin_true, oof_probs),
            "oof_calibrator_accuracy": oof_acc,
        }

    errors = [r for r in scored if not r["is_correct"]]
    provenance_meta = (
        load_claim_validation_metadata(dataset_path_or_examples)
        if isinstance(dataset_path_or_examples, str)
        else {
            "dataset_name": "In-Memory Claim Mapping Examples",
            "evidence_origin": "IN_MEMORY_EXAMPLES",
            "independently_human_reviewed": False,
            "review_status": "unspecified",
        }
    )
    return {
        "n_examples": len(scored),
        "evidence_origin": provenance_meta.get("evidence_origin", "INTERNAL_CURATED_VALIDATION_SET"),
        "independently_human_reviewed": bool(provenance_meta.get("independently_human_reviewed", False)),
        "review_status": provenance_meta.get("review_status", "curated_pending_independent_review"),
        "dataset_name": provenance_meta.get("dataset_name", ""),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(VALID_CLAIM_LABELS),
            "matrix": cm.tolist(),
        },
        "cv_calibration": cv_summary,
        "errors": errors,
        "scored_rows": scored,
    }


def evaluate_external_claim_validation(
    external_path: str = "data/claim_mapping_external_template.json",
    model=None,
    internal_dataset_path: str = "data/claim_mapping_validation_dataset.json",
    exact_sem: float = 0.64,
    exact_kw: float = 0.35,
    partial_sem: float = 0.26,
    partial_kw: float = 0.12,
) -> Dict:
    """Evaluate independently human-reviewed external claim pairs while enforcing zero leakage with internal examples."""
    if not os.path.exists(external_path):
        return {
            "external_path": external_path,
            "status": "AWAITING_EXTERNAL_HUMAN_REVIEWED_DATA",
            "evidence_origin": "EXTERNAL_INDEPENDENT_HUMAN_REVIEW",
            "independently_human_reviewed": False,
            "external_examples_count": 0,
            "internal_overlap_count": 0,
            "metrics": None,
        }

    with open(external_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    raw_examples = payload.get("examples", [])

    if not raw_examples:
        return {
            "external_path": external_path,
            "status": "AWAITING_EXTERNAL_HUMAN_REVIEWED_DATA",
            "evidence_origin": payload.get("evidence_origin", "EXTERNAL_INDEPENDENT_HUMAN_REVIEW"),
            "independently_human_reviewed": False,
            "external_examples_count": 0,
            "internal_overlap_count": 0,
            "review_status": payload.get("review_status", "pending_external_annotations"),
            "metrics": None,
        }

    internal_elems = set()
    internal_passages = set()
    if internal_dataset_path and os.path.exists(internal_dataset_path):
        for ex in load_claim_validation_dataset(internal_dataset_path):
            internal_elems.add(str(ex.get("element_text", "")).strip().lower())
            internal_passages.add(str(ex.get("passage_text", "")).strip().lower())

    validated: List[Dict] = []
    reviewers = set()
    overlap_count = 0
    for idx, ex in enumerate(raw_examples):
        rev_id = str(ex.get("reviewer_id", "")).strip()
        if rev_id.lower() in RESERVED_CLAIM_REVIEWER_IDS:
            raise ValueError(f"External claim example {idx} has missing or reserved reviewer_id '{rev_id}'.")
        lbl = str(ex.get("label", "")).strip().title()
        if lbl not in VALID_CLAIM_LABELS:
            raise ValueError(f"External claim example {idx} has invalid label '{ex.get('label')}'.")
        el = str(ex.get("element_text", "")).strip()
        pa = str(ex.get("passage_text", "")).strip()
        if not el or not pa:
            raise ValueError(f"External claim example {idx} is missing element_text or passage_text.")
        if el.lower() in internal_elems or pa.lower() in internal_passages:
            overlap_count += 1
        reviewers.add(rev_id)
        item = dict(ex)
        item["label"] = lbl
        validated.append(item)

    if overlap_count > 0:
        raise ValueError(
            f"Data leakage detected: {overlap_count} external claim examples overlap internal examples in {internal_dataset_path}."
        )
    if model is None:
        raise ValueError("A sentence-encoding model must be provided to evaluate populated external claim pairs.")

    eval_out = evaluate_claim_mapping_pipeline(
        validated,
        model=model,
        exact_sem=exact_sem,
        exact_kw=exact_kw,
        partial_sem=partial_sem,
        partial_kw=partial_kw,
    )
    eval_out["evidence_origin"] = "EXTERNAL_INDEPENDENT_HUMAN_REVIEW"
    eval_out["independently_human_reviewed"] = True
    eval_out["review_status"] = "human_reviewed"
    eval_out["reviewers"] = sorted(reviewers)
    return {
        "external_path": external_path,
        "status": "VERIFIED_EXTERNAL_CLAIM_VALIDATION",
        "evidence_origin": "EXTERNAL_INDEPENDENT_HUMAN_REVIEW",
        "independently_human_reviewed": True,
        "external_examples_count": len(validated),
        "internal_overlap_count": 0,
        "reviewers": sorted(reviewers),
        "metrics": eval_out,
    }


class ClaimConfidenceCalibrator:
    """Empirical Platt/logistic confidence calibrator for claim element-to-passage similarity scores."""

    def __init__(self):
        self.is_fitted: bool = False
        self._bin_clf: Optional[LogisticRegression] = None
        self._multi_clf: Optional[LogisticRegression] = None
        self.calibration_metrics: Dict = {}

    @staticmethod
    def _featurize(sem: float, kw: float) -> List[float]:
        return [float(sem), float(kw), float(0.65 * sem + 0.35 * kw)]

    def fit(self, train_examples: List[Dict], eval_examples: Optional[List[Dict]] = None) -> Dict:
        """Fit confidence calibration on manually labeled examples and evaluate Brier/ECE metrics."""
        if len(train_examples) < 6:
            raise ValueError("Need at least 6 labeled examples spanning multiple classes to fit calibrator.")

        X_tr = np.array(
            [self._featurize(float(ex["semantic_similarity"]), float(ex["keyword_overlap"])) for ex in train_examples],
            dtype=np.float64,
        )
        y_tr_lbl = [str(ex["label"]).strip().title() for ex in train_examples]
        for lbl in y_tr_lbl:
            if lbl not in VALID_CLAIM_LABELS:
                raise ValueError(f"Invalid label '{lbl}'. Expected one of {VALID_CLAIM_LABELS}.")

        y_tr_bin = np.array([1 if lbl in ("Exact", "Partial") else 0 for lbl in y_tr_lbl], dtype=np.int32)
        if len(set(y_tr_bin.tolist())) < 2:
            raise ValueError("Training examples must include both match (Exact/Partial) and Missing labels.")

        self._bin_clf = LogisticRegression(random_state=42)
        self._bin_clf.fit(X_tr, y_tr_bin)

        if len(set(y_tr_lbl)) >= 2:
            self._multi_clf = LogisticRegression(random_state=42)
            self._multi_clf.fit(X_tr, y_tr_lbl)
        else:
            self._multi_clf = None

        self.is_fitted = True

        target_eval = eval_examples if eval_examples else train_examples
        X_ev = np.array(
            [self._featurize(float(ex["semantic_similarity"]), float(ex["keyword_overlap"])) for ex in target_eval],
            dtype=np.float64,
        )
        y_ev_lbl = [str(ex["label"]).strip().title() for ex in target_eval]
        y_ev_bin = np.array([1 if lbl in ("Exact", "Partial") else 0 for lbl in y_ev_lbl], dtype=np.int32)
        probs = self._bin_clf.predict_proba(X_ev)[:, 1]

        brier = float(brier_score_loss(y_ev_bin, probs))
        ece = compute_expected_calibration_error(y_ev_bin, probs)
        threshold_eval = evaluate_claim_thresholds(target_eval)

        self.calibration_metrics = {
            "evaluated_on": "held_out_eval" if eval_examples else "train_resubstitution",
            "n_train": len(train_examples),
            "n_eval": len(target_eval),
            "brier_score": round(brier, 4),
            "ece": ece,
            "threshold_accuracy": threshold_eval["accuracy"],
            "threshold_macro_f1": threshold_eval["macro_f1"],
            "per_class": threshold_eval["per_class"],
        }
        return self.calibration_metrics

    def predict_confidence(self, semantic_sim: float, keyword_overlap: float) -> Dict:
        """Return calibrated match probability when fitted, or explicit uncalibrated status otherwise."""
        raw_score = round(float(0.65 * semantic_sim + 0.35 * keyword_overlap), 4)
        if not self.is_fitted or self._bin_clf is None:
            return {
                "raw_match_score": raw_score,
                "calibrated_confidence": None,
                "class_probabilities": {},
                "is_calibrated": False,
                "evidence_confidence_note": (
                    "Uncalibrated heuristic threshold indicator only; not calibrated on human-labeled "
                    "judgments and NOT a legal determination of anticipation or novelty."
                ),
            }

        feats = np.array([self._featurize(semantic_sim, keyword_overlap)], dtype=np.float64)
        p_match = float(self._bin_clf.predict_proba(feats)[0, 1])
        class_probs: Dict[str, float] = {}
        if self._multi_clf is not None:
            raw_probs = self._multi_clf.predict_proba(feats)[0]
            class_probs = {
                str(cls_lbl): round(float(p), 4)
                for cls_lbl, p in zip(self._multi_clf.classes_, raw_probs)
            }
        return {
            "raw_match_score": raw_score,
            "calibrated_confidence": round(p_match, 4),
            "class_probabilities": class_probs,
            "is_calibrated": True,
            "evidence_confidence_note": (
                "Empirically calibrated textual match probability (Brier/ECE audited); "
                "indicative evidence only — NOT a legal finding of anticipation or novelty."
            ),
        }


def load_claim_match_corrections(
    store_path: str = DEFAULT_CLAIM_CORRECTIONS_PATH,
) -> List[Dict]:
    """Load persistent human reviewer corrections for claim-element matches."""
    if not store_path or not os.path.exists(store_path):
        return []
    rows: List[Dict] = []
    with open(store_path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            try:
                rows.append(json.loads(raw))
            except Exception:
                continue
    return rows


def save_claim_match_correction(
    patent_id: str,
    element_id: str,
    element_text: str,
    automated_status: str,
    human_status: str,
    reviewer_id: str,
    corrected_passage: str = "",
    corrected_identifier: str = "",
    rationale: str = "",
    query_text: str = "",
    evidence_type: str = "",
    store_path: str = DEFAULT_CLAIM_CORRECTIONS_PATH,
) -> Dict:
    """Persist a human reviewer's correction/grade for an automated claim-element match."""
    norm_human = str(human_status or "").strip().title()
    if norm_human not in VALID_CLAIM_LABELS:
        raise ValueError(f"human_status must be one of {VALID_CLAIM_LABELS}, got '{human_status}'.")
    norm_auto = str(automated_status or "Missing").strip().title()
    if norm_auto not in VALID_CLAIM_LABELS:
        norm_auto = "Missing"
    rev = str(reviewer_id or "").strip()
    if not rev or rev.lower() in RESERVED_CLAIM_REVIEWER_IDS:
        raise ValueError(f"reviewer_id '{reviewer_id}' must be a non-empty independent reviewer identifier.")

    pid = str(patent_id or "").strip()
    eid = str(element_id or "").strip()
    if not pid or not eid:
        raise ValueError("patent_id and element_id must be non-empty.")

    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "patent_id": pid,
        "element_id": eid,
        "element_text": str(element_text or "").strip(),
        "query_text": str(query_text or "").strip(),
        "automated_status": norm_auto,
        "human_status": norm_human,
        "overridden": norm_human != norm_auto,
        "reviewer_id": rev,
        "corrected_passage": str(corrected_passage or "").strip(),
        "corrected_identifier": str(corrected_identifier or "").strip(),
        "evidence_type": str(evidence_type or "").strip(),
        "rationale": str(rationale or "").strip(),
    }

    existing = load_claim_match_corrections(store_path)
    updated = False
    for idx, row in enumerate(existing):
        if (
            row.get("patent_id") == entry["patent_id"]
            and row.get("element_id") == entry["element_id"]
            and row.get("element_text") == entry["element_text"]
        ):
            existing[idx] = entry
            updated = True
            break
    if not updated:
        existing.append(entry)

    os.makedirs(os.path.dirname(store_path) or ".", exist_ok=True)
    with open(store_path, "w", encoding="utf-8") as f:
        for row in existing:
            f.write(json.dumps(row) + "\n")
    return entry


def apply_human_corrections_to_mappings(
    mappings_by_patent: Dict[str, List[Dict]],
    store_path: str = DEFAULT_CLAIM_CORRECTIONS_PATH,
) -> Dict[str, List[Dict]]:
    """Apply saved human reviewer corrections onto automated claim mappings while preserving audit history."""
    corrections = load_claim_match_corrections(store_path)
    if not corrections or not mappings_by_patent:
        return mappings_by_patent

    by_key: Dict[Tuple[str, str, str], Dict] = {}
    by_pid_eid: Dict[Tuple[str, str], Dict] = {}
    for c in corrections:
        pid = str(c.get("patent_id", "")).strip()
        eid = str(c.get("element_id", "")).strip()
        etxt = str(c.get("element_text", "")).strip().lower()
        by_key[(pid, eid, etxt)] = c
        by_pid_eid[(pid, eid)] = c

    for pid, m_list in mappings_by_patent.items():
        for m in m_list:
            m.setdefault("automated_status", m.get("status", "Missing"))
            m.setdefault("human_corrected", False)
            m.setdefault("human_reviewer_id", "")
            m.setdefault("human_rationale", "")
            key_exact = (str(pid), str(m.get("element_id", "")), str(m.get("element_text", "")).strip().lower())
            corr = by_key.get(key_exact) or by_pid_eid.get((str(pid), str(m.get("element_id", ""))))
            if corr is not None:
                m["automated_status"] = m.get("automated_status", m.get("status", "Missing"))
                m["status"] = corr["human_status"]
                m["human_corrected"] = True
                m["human_reviewer_id"] = corr.get("reviewer_id", "")
                m["human_rationale"] = corr.get("rationale", "")
                if corr.get("corrected_passage"):
                    m["supporting_passage"] = corr["corrected_passage"]
                if corr.get("corrected_identifier"):
                    m["passage_location"] = corr["corrected_identifier"]
                    m["identifier"] = corr["corrected_identifier"]
                    m["citation_ref"] = f"{pid} | {corr['corrected_identifier']}"
    return mappings_by_patent


def export_claim_match_corrections(
    out_path: str = "results/exported_claim_corrections.json",
    store_path: str = DEFAULT_CLAIM_CORRECTIONS_PATH,
) -> Dict:
    """Export all human claim-element match grades and corrections as structured JSON."""
    corrections = load_claim_match_corrections(store_path)
    payload = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_corrections": len(corrections),
        "overridden_count": sum(1 for c in corrections if c.get("overridden")),
        "reviewers": sorted({str(c.get("reviewer_id", "")) for c in corrections if c.get("reviewer_id")}),
        "legal_disclaimer": LEGAL_DISCLAIMER,
        "corrections": corrections,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def map_claims_for_results(
    elements: List[Dict],
    results_df: pd.DataFrame,
    model,
    calibrator: Optional[ClaimConfidenceCalibrator] = None,
    corrections_path: Optional[str] = DEFAULT_CLAIM_CORRECTIONS_PATH,
) -> Dict[str, List[Dict]]:
    """Map every extracted invention element against each retrieved patent's passages."""
    if not elements or results_df is None or results_df.empty:
        return {}

    all_passages: List[Dict] = []
    patent_passage_slices: Dict[str, Tuple[int, int]] = {}

    for _, row in results_df.iterrows():
        row_dict = row.to_dict()
        pid = str(row_dict.get("patent_id", ""))
        start = len(all_passages)
        p_list = split_patent_passages(row_dict)
        all_passages.extend(p_list)
        patent_passage_slices[pid] = (start, len(all_passages))

    if not all_passages:
        return {str(pid): [] for pid in patent_passage_slices}

    elem_texts = [e["text"] for e in elements]
    passage_texts = [p["text"] for p in all_passages]

    elem_embs = model.encode(elem_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    pass_embs = model.encode(passage_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    sim_matrix = np.clip((np.asarray(elem_embs) @ np.asarray(pass_embs).T), 0.0, 1.0)

    section_priority = {"Claims": 0.03, "Description": 0.02, "Abstract": 0.01, "Title": 0.0}
    mappings_by_patent: Dict[str, List[Dict]] = {}

    for pid, (s_idx, e_idx) in patent_passage_slices.items():
        patent_mappings: List[Dict] = []
        if s_idx == e_idx:
            for elem in elements:
                patent_mappings.append({
                    "element_id": elem["element_id"],
                    "element_text": elem["text"],
                    "element_source": elem["source"],
                    "element_claim_type": elem.get("claim_type", "non_claim"),
                    "is_independent_limitation": bool(elem.get("is_independent_limitation", False)),
                    "element_limitation_id": elem.get("limitation_id", ""),
                    "status": "Missing",
                    "automated_status": "Missing",
                    "human_corrected": False,
                    "human_reviewer_id": "",
                    "human_rationale": "",
                    "semantic_similarity": 0.0,
                    "keyword_overlap": 0.0,
                    "direct_textual_score": 0.0,
                    "has_direct_textual_evidence": False,
                    "evidence_type": "No Supporting Evidence",
                    "exact_phrase_matches": [],
                    "raw_match_score": 0.0,
                    "calibrated_confidence": None,
                    "is_calibrated": False,
                    "matched_terms": [],
                    "missing_terms": list(elem["tokens"]),
                    "supporting_passage": "",
                    "section": "None",
                    "claim_id": "",
                    "paragraph_id": "",
                    "identifier": "None",
                    "char_start": 0,
                    "char_end": 0,
                    "citation_ref": f"{pid} | None",
                    "passage_idx": -1,
                    "passage_location": "None",
                    "patent_id": pid,
                    "source_url": "",
                    "evidence_confidence_note": "No supporting text section available; algorithmic check only.",
                })
            mappings_by_patent[pid] = patent_mappings
            continue

        for ei, elem in enumerate(elements):
            elem_toks = set(elem["tokens"])
            best_score = -1.0
            best_payload = None

            for pi in range(s_idx, e_idx):
                p_info = all_passages[pi]
                sem_sim = float(sim_matrix[ei, pi])
                matched = sorted(elem_toks.intersection(p_info["tokens"]))
                kw_overlap = len(matched) / max(1, len(elem_toks))
                combined = 0.65 * sem_sim + 0.35 * kw_overlap + section_priority.get(p_info["section"], 0.0)
                if combined > best_score:
                    best_score = combined
                    best_payload = (sem_sim, kw_overlap, matched, p_info)

            sem_sim, kw_overlap, matched, p_info = best_payload
            status = classify_element_match(sem_sim, kw_overlap)
            missing_terms = sorted(elem_toks - set(matched))
            textual_ev = compute_direct_textual_evidence(elem["text"], p_info["text"], semantic_sim=sem_sim)
            conf_info = (
                calibrator.predict_confidence(sem_sim, kw_overlap)
                if calibrator is not None
                else ClaimConfidenceCalibrator().predict_confidence(sem_sim, kw_overlap)
            )
            ident = p_info.get("identifier") or f"{p_info['section']} #{p_info['passage_idx'] + 1}"
            patent_mappings.append({
                "element_id": elem["element_id"],
                "element_text": elem["text"],
                "element_source": elem["source"],
                "element_claim_type": elem.get("claim_type", "non_claim"),
                "is_independent_limitation": bool(elem.get("is_independent_limitation", False)),
                "element_limitation_id": elem.get("limitation_id", ""),
                "status": status,
                "automated_status": status,
                "human_corrected": False,
                "human_reviewer_id": "",
                "human_rationale": "",
                "semantic_similarity": round(sem_sim, 3),
                "keyword_overlap": round(kw_overlap, 3),
                "direct_textual_score": textual_ev["direct_textual_score"],
                "has_direct_textual_evidence": textual_ev["has_direct_textual_evidence"],
                "evidence_type": textual_ev["evidence_type"],
                "exact_phrase_matches": textual_ev["exact_phrase_matches"],
                "raw_match_score": conf_info["raw_match_score"],
                "calibrated_confidence": conf_info["calibrated_confidence"],
                "is_calibrated": conf_info["is_calibrated"],
                "matched_terms": matched,
                "missing_terms": missing_terms,
                "supporting_passage": p_info["text"],
                "section": p_info["section"],
                "claim_id": p_info.get("claim_id", ""),
                "paragraph_id": p_info.get("paragraph_id", ""),
                "identifier": ident,
                "char_start": p_info.get("char_start", 0),
                "char_end": p_info.get("char_end", 0),
                "citation_ref": f"{pid} | {ident}",
                "passage_idx": p_info["passage_idx"],
                "passage_location": ident,
                "patent_id": pid,
                "source_url": p_info["source_url"],
                "evidence_confidence_note": conf_info["evidence_confidence_note"],
            })

        mappings_by_patent[pid] = patent_mappings

    if corrections_path:
        apply_human_corrections_to_mappings(mappings_by_patent, store_path=corrections_path)

    return mappings_by_patent


def build_patent_explanations(
    query_text: str,
    elements: List[Dict],
    results_df: pd.DataFrame,
    model,
    retrieval_mode: str = "hybrid_weighted",
    retrieval_scope: str = "whole_document",
    calibrator: Optional[ClaimConfidenceCalibrator] = None,
    corrections_path: Optional[str] = DEFAULT_CLAIM_CORRECTIONS_PATH,
) -> List[Dict]:
    """Generate structured, explainable retrieval rationale for every retrieved patent."""
    if results_df is None or results_df.empty:
        return []

    query_tokens = set(patent_tokenize(query_text))
    claim_mappings = (
        map_claims_for_results(elements, results_df, model, calibrator=calibrator, corrections_path=corrections_path)
        if elements
        else {}
    )
    explanations: List[Dict] = []

    for rank, (_, row) in enumerate(results_df.iterrows(), start=1):
        row_d = row.to_dict()
        pid = str(row_d.get("patent_id", ""))
        doc_tokens = set(patent_tokenize(row_d.get("text", "")))
        matched_kw = sorted(query_tokens.intersection(doc_tokens))
        missing_kw = sorted(query_tokens - doc_tokens)
        kw_coverage = round(len(matched_kw) / max(1, len(query_tokens)), 3)

        sec_scores = {
            sec: round(float(row_d.get(f"{sec}_score", 0.0)), 4)
            for sec in PATENT_SECTIONS
            if f"{sec}_score" in row_d
        }

        el_maps = claim_mappings.get(pid, [])
        exact_n = sum(1 for m in el_maps if m["status"] == "Exact")
        partial_n = sum(1 for m in el_maps if m["status"] == "Partial")
        missing_n = sum(1 for m in el_maps if m["status"] == "Missing")
        direct_n = sum(1 for m in el_maps if m.get("has_direct_textual_evidence"))
        sem_only_n = sum(1 for m in el_maps if "Semantic Similarity Only" in str(m.get("evidence_type", "")))
        human_corr_n = sum(1 for m in el_maps if m.get("human_corrected"))

        # Top supporting passages (deduplicated, preserving claim/paragraph identifiers)
        seen_passages = set()
        supporting_passages = []
        for m in sorted(el_maps, key=lambda x: (x["status"] == "Exact", x["semantic_similarity"]), reverse=True):
            p_txt = m["supporting_passage"]
            if p_txt and p_txt not in seen_passages and m["status"] != "Missing":
                seen_passages.add(p_txt)
                supporting_passages.append({
                    "patent_id": pid,
                    "section": m["section"],
                    "identifier": m.get("identifier", m["section"]),
                    "claim_id": m.get("claim_id", ""),
                    "paragraph_id": m.get("paragraph_id", ""),
                    "citation_ref": m.get("citation_ref", f"{pid} | {m['section']}"),
                    "passage": p_txt,
                    "matched_terms": m["matched_terms"],
                    "exact_phrase_matches": m.get("exact_phrase_matches", []),
                    "similarity": m["semantic_similarity"],
                    "direct_textual_score": m.get("direct_textual_score", 0.0),
                    "evidence_type": m.get("evidence_type", ""),
                    "status": m["status"],
                    "human_corrected": bool(m.get("human_corrected", False)),
                    "source_url": str(row_d.get("source_url", "")),
                })

        # Fallback supporting passage from claims/abstract if no claim mappings exceeded Partial threshold
        if not supporting_passages:
            for sec_lbl, col_name in [("Claims", "claims"), ("Description", "description"), ("Abstract", "abstract")]:
                txt = str(row_d.get(col_name, "")).strip()
                if txt:
                    supporting_passages.append({
                        "patent_id": pid,
                        "section": sec_lbl,
                        "identifier": f"{sec_lbl} #1",
                        "claim_id": "Claim 1" if sec_lbl == "Claims" else "",
                        "paragraph_id": f"{sec_lbl} #1" if sec_lbl != "Claims" else "",
                        "citation_ref": f"{pid} | {sec_lbl} #1",
                        "passage": txt[:320] + ("..." if len(txt) > 320 else ""),
                        "matched_terms": matched_kw[:6],
                        "exact_phrase_matches": [],
                        "similarity": round(float(row_d.get("semantic_score", 0.0)), 3),
                        "direct_textual_score": 0.0,
                        "evidence_type": "Contextual Summary Only",
                        "status": "Contextual",
                        "human_corrected": False,
                        "source_url": str(row_d.get("source_url", "")),
                    })
                    break

        # Construct clear reasons why this patent was retrieved
        reasons: List[str] = []
        sem_s = float(row_d.get("semantic_score", 0.0))
        lex_s = float(row_d.get("lexical_score", 0.0))
        hyb_s = float(row_d.get("hybrid_score", 0.0))

        if sem_s >= 0.72:
            reasons.append(f"Strong dense semantic similarity ({sem_s:.3f}) with invention architecture.")
        elif sem_s >= 0.55:
            reasons.append(f"Moderate semantic alignment ({sem_s:.3f}) across technical concepts.")

        if matched_kw:
            top_kws = ", ".join(matched_kw[:6])
            reasons.append(
                f"BM25 lexical overlap ({lex_s:.3f}) matched {len(matched_kw)}/{max(1, len(query_tokens))} "
                f"key technical terms: {top_kws}."
            )
        else:
            reasons.append("Retrieved primarily via conceptual/synonym semantic proximity despite low exact keyword overlap.")

        if sec_scores:
            active_sec = {k: v for k, v in sec_scores.items() if v > 0}
            if active_sec:
                best_sec = max(active_sec, key=active_sec.get)
                reasons.append(
                    f"Strongest section-level match in {best_sec.title()} ({active_sec[best_sec]:.3f}) "
                    f"under {retrieval_scope.replace('_', '-')} scoring."
                )

        if retrieval_mode in ("neural_rerank", "rrf_rerank") and "rerank_score" in row_d:
            reasons.append(f"Cross-Encoder neural re-ranker assigned normalized score {float(row_d['rerank_score']):.3f}.")

        if el_maps:
            reasons.append(
                f"Claim element alignment: {exact_n} Exact, {partial_n} Partial, {missing_n} Missing "
                f"({direct_n} with direct textual evidence, {sem_only_n} semantic-only, {human_corr_n} human-reviewed)."
            )

        explanations.append({
            "rank": rank,
            "patent_id": pid,
            "family_id": str(row_d.get("family_id", "")),
            "family_id_source": str(row_d.get("family_id_source", "")),
            "family_size": int(row_d.get("family_size", 1) or 1),
            "collapsed_family_members": str(row_d.get("collapsed_family_members", "")),
            "title": str(row_d.get("title", "")),
            "cpc_class": str(row_d.get("cpc_class", "")),
            "ipc_section": str(row_d.get("ipc_section", "")),
            "classification_boost": round(float(row_d.get("classification_boost", 0.0) or 0.0), 4),
            "assignee": str(row_d.get("assignee", "")),
            "priority_date": str(row_d.get("priority_date", "")),
            "filing_date": str(row_d.get("filing_date", "")),
            "publication_date": str(row_d.get("publication_date", "")),
            "temporal_eligibility": str(row_d.get("temporal_eligibility", "")),
            "source_url": str(row_d.get("source_url", "")),
            "data_provenance": str(row_d.get("data_provenance", "")),
            "metadata_verified": str(row_d.get("metadata_verified", "")).lower() in ("true", "1", "yes"),
            "is_synthetic": str(row_d.get("is_synthetic", "")).lower() in ("true", "1", "yes"),
            "overall_score": round(hyb_s, 4),
            "lexical_score": round(lex_s, 4),
            "semantic_score": round(sem_s, 4),
            "rerank_score": round(float(row_d.get("rerank_score", hyb_s)), 4),
            "section_scores": sec_scores,
            "matched_keywords": matched_kw,
            "missing_keywords": missing_kw,
            "keyword_coverage": kw_coverage,
            "claim_mappings": el_maps,
            "claim_summary": {
                "exact": exact_n,
                "partial": partial_n,
                "missing": missing_n,
                "direct_textual": direct_n,
                "semantic_only": sem_only_n,
                "human_corrected": human_corr_n,
            },
            "supporting_passages": supporting_passages,
            "reasons": reasons,
            "disclaimer": LEGAL_DISCLAIMER,
        })

    return explanations
