from __future__ import annotations
import re
from typing import Any, Dict, List
import numpy as np
import pandas as pd

class ClaimEvidenceAnalyzer:
    """Similarity-based claim evidence analysis; not a legal conclusion."""
    def __init__(self, model, strong_threshold=0.70, related_threshold=0.48, max_passage_chars=800):
        if strong_threshold < related_threshold:
            raise ValueError("strong_threshold must be >= related_threshold")
        self.model = model
        self.strong_threshold = float(strong_threshold)
        self.related_threshold = float(related_threshold)
        self.max_passage_chars = int(max_passage_chars)

    @staticmethod
    def _split_claim(claim_text: str) -> List[str]:
        raw = re.split(r";\s*|\.\s+(?=[A-Z0-9])|\bwherein\b|\bcomprising:?\b", str(claim_text), flags=re.I)
        clauses = []
        for c in raw:
            cleaned = re.sub(r"^\s*(?:\d+[\.\)]|\([a-z0-9]+\)|and\s+)\s*", "", c.strip(), flags=re.I)
            if len(cleaned) > 15:
                clauses.append(cleaned)
        return clauses or [str(claim_text).strip()]

    @staticmethod
    def _source_parts(row: pd.Series) -> List[Dict[str, str]]:
        parts = []
        patent_id = str(row.get("patent_id", "") or "")
        for field, label in (("claims", "Claims"), ("abstract", "Abstract"), ("description", "Description"), ("text", "Indexed text")):
            value = str(row.get(field, "") or "").strip()
            if not value:
                continue
            chunks = [s.strip() for s in re.split(r"(?<=[.!?;])\s+|\n+", value) if len(s.strip()) > 15]
            for chunk in chunks[:400]:
                parts.append({"patent_id": patent_id, "source_field": field, "source_label": label, "passage": chunk})
        return parts

    def analyze(self, claim_text: str, source_row: pd.Series) -> List[Dict[str, Any]]:
        if not str(claim_text or "").strip():
            return []
        clauses = self._split_claim(claim_text)
        source_parts = self._source_parts(source_row)
        source_url = str(source_row.get("source_url", "") or "")
        if not source_parts:
            return [{
                "index": i + 1, "limitation_text": clause, "similarity_score": None,
                "evidence_indicator": "No source passage available", "indicator_code": "NO_SOURCE_PASSAGE",
                "matching_passage": "", "source_patent_id": str(source_row.get("patent_id", "") or ""),
                "source_field": "", "source_url": source_url, "legal_conclusion": False,
            } for i, clause in enumerate(clauses)]

        passages = [p["passage"] for p in source_parts]
        source_embeddings = np.asarray(self.model.encode(passages, normalize_embeddings=True, show_progress_bar=False))
        clause_embeddings = np.asarray(self.model.encode(clauses, normalize_embeddings=True, show_progress_bar=False))
        sim_matrix = clause_embeddings @ source_embeddings.T
        output = []
        for i, clause in enumerate(clauses):
            best_idx = int(np.argmax(sim_matrix[i]))
            score = float(sim_matrix[i][best_idx])
            source = source_parts[best_idx]
            passage = source["passage"]
            if len(passage) > self.max_passage_chars:
                passage = passage[:self.max_passage_chars].rstrip() + "..."
            if score >= self.strong_threshold:
                indicator, code = "Strong similarity-based evidence", "STRONG_SIMILARITY"
            elif score >= self.related_threshold:
                indicator, code = "Related similarity-based evidence", "RELATED_SIMILARITY"
            else:
                indicator, code = "Low similarity-based evidence", "LOW_SIMILARITY"
            output.append({
                "index": i + 1, "limitation_text": clause, "similarity_score": round(score, 3),
                "evidence_indicator": indicator, "indicator_code": code, "matching_passage": passage,
                "source_patent_id": source["patent_id"], "source_field": source["source_field"],
                "source_field_label": source["source_label"], "source_url": source_url,
                "legal_conclusion": False,
                "interpretation_note": "Similarity score is an evidence-retrieval signal; it does not establish anticipation, obviousness, novelty, inventive step, or patentability.",
            })
        return output
