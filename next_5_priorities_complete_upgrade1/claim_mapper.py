"""Claim-Level Evidence Mapping & Explainable Prior-Art Retrieval Module.

Provides:
1. Extraction of atomic technical elements from an invention disclosure (title, abstract, description, claims).
2. Batched semantic + lexical element-to-passage matching against retrieved patents' claims, descriptions, and abstracts.
3. Classification into Exact, Partial, and Missing evidence matches with supporting passages & citations.
4. Per-patent retrieval explanations (scores, matched keywords, section contributions, and reasons).

Note: Outputs represent algorithmic textual/semantic evidence indicators only and NEVER a legal
determination of patent novelty or patentability.
"""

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
from sklearn.model_selection import StratifiedKFold

from search_engine import PATENT_SECTIONS, patent_tokenize

LEGAL_DISCLAIMER = (
    "Evidence mapping reflects algorithmic lexical and semantic similarity across indexed text sections "
    "and does NOT constitute a legal determination of patent novelty, anticipation (35 U.S.C. § 102), "
    "or obviousness (35 U.S.C. § 103)."
)

VALID_CLAIM_LABELS = ("Missing", "Partial", "Exact")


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
        cleaned = re.sub(r"^\s*\d+\.\s*", "", line).strip(" .;,:-")
        if not cleaned:
            continue
        toks = patent_tokenize(cleaned)
        if len(toks) >= 2 and len(cleaned) >= 12:
            clauses.append(cleaned)
    return clauses


def extract_invention_elements(
    title: str = "",
    abstract: str = "",
    description: str = "",
    claims: str = "",
    max_elements: int = 10,
) -> List[Dict]:
    """Extract individual technical elements from the user's invention disclosure."""
    sources = [
        ("Claims", claims),
        ("Abstract", abstract),
        ("Description", description),
        ("Title", title),
    ]

    elements: List[Dict] = []
    seen_token_sigs: List[set] = []

    for src_name, src_text in sources:
        clauses = _split_clauses(src_text)
        # If title is a single short phrase, preserve it if no claims/abstract clauses exist
        if src_name == "Title" and not clauses and str(src_text).strip():
            clauses = [str(src_text).strip()]

        for clause in clauses:
            toks = set(patent_tokenize(clause))
            if not toks:
                continue
            # Deduplicate near-identical clauses across title/abstract/claims
            is_dup = False
            for sig in seen_token_sigs:
                union = len(toks | sig)
                if union > 0 and (len(toks & sig) / union) >= 0.78:
                    is_dup = True
                    break
            if is_dup:
                continue

            seen_token_sigs.append(toks)
            elements.append({
                "element_id": f"E{len(elements) + 1}",
                "text": clause,
                "source": src_name,
                "tokens": sorted(toks),
            })
            if len(elements) >= max_elements:
                return elements

    return elements


def split_patent_passages(patent_row: Dict) -> List[Dict]:
    """Extract section-tagged passages from a patent record (prioritizing claims & description)."""
    passages: List[Dict] = []
    section_map = [
        ("Claims", patent_row.get("claims", "")),
        ("Description", patent_row.get("description", "")),
        ("Abstract", patent_row.get("abstract", "")),
        ("Title", patent_row.get("title", "")),
    ]
    patent_id = str(patent_row.get("patent_id", "UNKNOWN"))
    source_url = str(patent_row.get("source_url", ""))

    for sec_label, sec_text in section_map:
        clauses = _split_clauses(sec_text)
        if not clauses and str(sec_text or "").strip():
            clauses = [str(sec_text).strip()]
        for idx, clause in enumerate(clauses):
            toks = set(patent_tokenize(clause))
            if not toks:
                continue
            passages.append({
                "patent_id": patent_id,
                "section": sec_label,
                "passage_idx": idx,
                "text": clause,
                "tokens": toks,
                "source_url": source_url,
            })
    return passages


def classify_element_match(
    semantic_sim: float,
    keyword_overlap: float,
    exact_sem: float = 0.66,
    exact_kw: float = 0.38,
    partial_sem: float = 0.42,
    partial_kw: float = 0.22,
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
    exact_sem: float = 0.66,
    exact_kw: float = 0.38,
    partial_sem: float = 0.42,
    partial_kw: float = 0.22,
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


def score_claim_validation_pairs(
    examples: List[Dict],
    model,
    exact_sem: float = 0.66,
    exact_kw: float = 0.38,
    partial_sem: float = 0.42,
    partial_kw: float = 0.22,
) -> List[Dict]:
    """Compute real semantic_similarity and keyword_overlap for raw (element_text, passage_text) pairs."""
    if not examples:
        return []
    elem_texts = [str(ex["element_text"]) for ex in examples]
    pass_texts = [str(ex["passage_text"]) for ex in examples]
    elem_embs = np.asarray(model.encode(elem_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False))
    pass_embs = np.asarray(model.encode(pass_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False))
    cos_sims = np.clip(np.sum(elem_embs * pass_embs, axis=1), 0.0, 1.0)

    scored: List[Dict] = []
    for idx, ex in enumerate(examples):
        e_toks = set(patent_tokenize(ex["element_text"]))
        p_toks = set(patent_tokenize(ex["passage_text"]))
        matched = sorted(e_toks.intersection(p_toks))
        kw_overlap = len(matched) / max(1, len(e_toks))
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
            "label": gold,
            "predicted_label": pred,
            "is_correct": pred == gold,
            "matched_terms": matched,
            "rationale": ex.get("rationale", ""),
        })
    return scored


def evaluate_claim_mapping_pipeline(
    dataset_path_or_examples,
    model,
    exact_sem: float = 0.66,
    exact_kw: float = 0.38,
    partial_sem: float = 0.42,
    partial_kw: float = 0.22,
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

    # Out-of-fold cross-validated calibration evaluation (avoids resubstitution optimism)
    cv_summary = {"n_folds": 0, "oof_brier_score": None, "oof_ece": None, "oof_calibrator_accuracy": None}
    min_class_count = min(int(sup[i]) for i in range(len(VALID_CLAIM_LABELS)) if int(sup[i]) > 0)
    k_folds = min(n_cv_folds, min_class_count)
    if k_folds >= 2 and len(scored) >= 10:
        skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=seed)
        oof_probs = np.zeros(len(scored), dtype=np.float64)
        oof_bin_true = np.array([1 if lbl in ("Exact", "Partial") else 0 for lbl in y_true], dtype=np.int32)
        oof_multi_preds = [""] * len(scored)
        for tr_idx, va_idx in skf.split(scored, y_true):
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
            "oof_brier_score": round(float(brier_score_loss(oof_bin_true, oof_probs)), 4),
            "oof_ece": compute_expected_calibration_error(oof_bin_true, oof_probs),
            "oof_calibrator_accuracy": oof_acc,
        }

    errors = [r for r in scored if not r["is_correct"]]
    return {
        "n_examples": len(scored),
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


def map_claims_for_results(
    elements: List[Dict],
    results_df: pd.DataFrame,
    model,
    calibrator: Optional[ClaimConfidenceCalibrator] = None,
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
                    "status": "Missing",
                    "semantic_similarity": 0.0,
                    "keyword_overlap": 0.0,
                    "raw_match_score": 0.0,
                    "calibrated_confidence": None,
                    "is_calibrated": False,
                    "matched_terms": [],
                    "missing_terms": list(elem["tokens"]),
                    "supporting_passage": "",
                    "section": "None",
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
            conf_info = (
                calibrator.predict_confidence(sem_sim, kw_overlap)
                if calibrator is not None
                else ClaimConfidenceCalibrator().predict_confidence(sem_sim, kw_overlap)
            )
            patent_mappings.append({
                "element_id": elem["element_id"],
                "element_text": elem["text"],
                "element_source": elem["source"],
                "status": status,
                "semantic_similarity": round(sem_sim, 3),
                "keyword_overlap": round(kw_overlap, 3),
                "raw_match_score": conf_info["raw_match_score"],
                "calibrated_confidence": conf_info["calibrated_confidence"],
                "is_calibrated": conf_info["is_calibrated"],
                "matched_terms": matched,
                "missing_terms": missing_terms,
                "supporting_passage": p_info["text"],
                "section": p_info["section"],
                "passage_idx": p_info["passage_idx"],
                "passage_location": f"{p_info['section']} #{p_info['passage_idx'] + 1}",
                "patent_id": pid,
                "source_url": p_info["source_url"],
                "evidence_confidence_note": conf_info["evidence_confidence_note"],
            })

        mappings_by_patent[pid] = patent_mappings

    return mappings_by_patent


def build_patent_explanations(
    query_text: str,
    elements: List[Dict],
    results_df: pd.DataFrame,
    model,
    retrieval_mode: str = "hybrid_weighted",
    retrieval_scope: str = "whole_document",
    calibrator: Optional[ClaimConfidenceCalibrator] = None,
) -> List[Dict]:
    """Generate structured, explainable retrieval rationale for every retrieved patent."""
    if results_df is None or results_df.empty:
        return []

    query_tokens = set(patent_tokenize(query_text))
    claim_mappings = map_claims_for_results(elements, results_df, model, calibrator=calibrator) if elements else {}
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

        # Top supporting passages (deduplicated)
        seen_passages = set()
        supporting_passages = []
        for m in sorted(el_maps, key=lambda x: (x["status"] == "Exact", x["semantic_similarity"]), reverse=True):
            p_txt = m["supporting_passage"]
            if p_txt and p_txt not in seen_passages and m["status"] != "Missing":
                seen_passages.add(p_txt)
                supporting_passages.append({
                    "patent_id": pid,
                    "section": m["section"],
                    "passage": p_txt,
                    "matched_terms": m["matched_terms"],
                    "similarity": m["semantic_similarity"],
                    "status": m["status"],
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
                        "passage": txt[:320] + ("..." if len(txt) > 320 else ""),
                        "matched_terms": matched_kw[:6],
                        "similarity": round(float(row_d.get("semantic_score", 0.0)), 3),
                        "status": "Contextual",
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
                f"Claim element alignment: {exact_n} Exact, {partial_n} Partial, and {missing_n} Missing "
                f"out of {len(el_maps)} extracted invention elements."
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
            "claim_summary": {"exact": exact_n, "partial": partial_n, "missing": missing_n},
            "supporting_passages": supporting_passages,
            "reasons": reasons,
            "disclaimer": LEGAL_DISCLAIMER,
        })

    return explanations
