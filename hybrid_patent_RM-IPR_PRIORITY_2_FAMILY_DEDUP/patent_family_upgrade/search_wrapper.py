
from __future__ import annotations

from typing import Any

from .dedup import deduplicate_families


class FamilyAwarePatentSearch:
    """
    Non-invasive wrapper around the repository's existing HybridPatentSearch.

    It asks the existing engine for an expanded ranked candidate pool, then
    applies family deduplication and finally returns the requested top_k.
    """

    def __init__(
        self,
        base_engine: Any,
        oversample_factor: int = 5,
        max_members_per_family: int = 1,
    ):
        if oversample_factor < 1:
            raise ValueError("oversample_factor must be >= 1")
        if max_members_per_family < 1:
            raise ValueError("max_members_per_family must be >= 1")

        self.base_engine = base_engine
        self.oversample_factor = int(oversample_factor)
        self.max_members_per_family = int(max_members_per_family)

    def search(self, query: str, top_k: int = 5, **kwargs):
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        candidate_k = max(
            int(top_k),
            int(top_k) * self.oversample_factor,
        )

        # Existing engine performs retrieval and optional re-ranking first.
        # Family deduplication happens only after that call returns.
        base_kwargs = dict(kwargs)
        base_kwargs["top_k"] = candidate_k

        ranked_results, analysis = self.base_engine.search(
            query=query,
            **base_kwargs,
        )

        final_results, family_stats = deduplicate_families(
            ranked_results=ranked_results,
            top_k=int(top_k),
            max_members_per_family=self.max_members_per_family,
        )

        analysis = dict(analysis or {})
        analysis["family_deduplication"] = family_stats
        analysis["family_deduplication_stage"] = (
            "after_existing_ranking_and_reranking_before_final_top_k"
        )
        analysis["family_candidate_k"] = candidate_k
        analysis["family_requested_top_k"] = int(top_k)

        return final_results, analysis
