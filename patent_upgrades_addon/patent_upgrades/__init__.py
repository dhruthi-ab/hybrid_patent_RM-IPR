__version__ = "1.0.0-additive"

from .core import (
    PatentMetadata,
    normalize_patent_table,
    group_patent_families,
    temporal_prior_art_filter,
    filter_by_classification,
    build_citation_network,
    analyze_claim_coverage,
    build_evidence_provenance,
    explain_retrieval,
    calibrated_research_confidence,
    record_feedback,
)
