from __future__ import annotations
from typing import Any, Dict, Optional, Tuple
import pandas as pd
from .evidence import ClaimEvidenceAnalyzer

class ClaimEvidenceSearch:
    """Additive wrapper around the existing HybridPatentSearch."""
    def __init__(self, *args, strong_threshold=0.70, related_threshold=0.48, **kwargs):
        from search_engine import HybridPatentSearch
        self.engine = HybridPatentSearch(*args, **kwargs)
        self.evidence_analyzer = ClaimEvidenceAnalyzer(self.engine.model, strong_threshold, related_threshold)

    def search(self, query: str, top_k: int = 10, claims_text: Optional[str] = None, **kwargs) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        results, analysis = self.engine.search(query=query, top_k=top_k, claims_text=None, **kwargs)
        analysis = dict(analysis or {})
        analysis["claim_evidence_version"] = "priority-4"
        analysis["claim_evidence_is_legal_conclusion"] = False
        analysis["claim_evidence_disclaimer"] = "Similarity-based evidence indicators are for research/retrieval support only. They are not legal conclusions and do not establish anticipation, obviousness, novelty, inventive step, or patentability."
        if results.empty or not claims_text:
            analysis["claim_limitations"] = []
            analysis["claim_evidence"] = []
            analysis["claim_evidence_status"] = "not_run"
            return results, analysis
        evidence = self.evidence_analyzer.analyze(claims_text, results.iloc[0])
        analysis["claim_limitations"] = evidence
        analysis["claim_evidence"] = evidence
        analysis["claim_evidence_status"] = "completed"
        analysis.pop("anticipation_matrix", None)
        return results, analysis
