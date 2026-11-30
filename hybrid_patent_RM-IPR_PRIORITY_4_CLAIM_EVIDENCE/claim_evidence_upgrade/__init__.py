"""Additive Priority 4 upgrade: similarity-based claim evidence indicators."""
from .evidence import ClaimEvidenceAnalyzer
from .search_wrapper import ClaimEvidenceSearch

__all__ = ["ClaimEvidenceAnalyzer", "ClaimEvidenceSearch"]
