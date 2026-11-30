
from __future__ import annotations

from typing import Any

from .classifier import apply_classification_filter


class ClassificationAwarePatentSearch:
    """
    Non-invasive wrapper around the existing HybridPatentSearch.

    It obtains an expanded ranked candidate pool from the existing engine and
    applies CPC/IPC matching to that pool before selecting the final top_k.

    No existing project source file is changed.
    """

    def __init__(
        self,
        base_engine: Any,
        oversample_factor: int = 10,
    ):
        if oversample_factor < 1:
            raise ValueError("oversample_factor must be >= 1")
        self.base_engine = base_engine
        self.oversample_factor = int(oversample_factor)

    def search(
        self,
        query: str,
        top_k: int = 5,
        classification_codes=None,
        classification_type: str = "auto",
        match_mode: str = "prefix",
        filter_mode: str = "strict",
        match_all: bool = False,
        boost: float = 0.10,
        **kwargs,
    ):
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        # Request a larger pool so classification filtering has more candidates
        # than the final requested top_k.
        candidate_k = max(int(top_k), int(top_k) * self.oversample_factor)

        base_kwargs = dict(kwargs)
        base_kwargs["top_k"] = candidate_k

        # Do not pass the old single ipc_filter. The new add-on evaluates actual
        # CPC/IPC fields after the existing retrieval/reranking stage.
        base_kwargs["ipc_filter"] = None

        ranked_results, analysis = self.base_engine.search(
            query=query,
            **base_kwargs,
        )

        final_results, classification_report = apply_classification_filter(
            ranked_results,
            classification_codes=classification_codes,
            classification_type=classification_type,
            match_mode=match_mode,
            filter_mode=filter_mode,
            match_all=match_all,
            boost=boost,
        )

        final_results = final_results.head(int(top_k)).reset_index(drop=True)

        analysis = dict(analysis or {})
        analysis["classification"] = classification_report
        analysis["classification_candidate_k"] = candidate_k
        analysis["classification_requested_top_k"] = int(top_k)
        analysis["classification_stage"] = (
            "after_existing_retrieval_and_reranking_before_final_top_k"
        )

        # Explicitly surface the no-result case.
        if filter_mode == "strict" and classification_report["status"] == "no_matches":
            analysis["classification_no_results_message"] = (
                "No retrieved candidate matched the requested CPC/IPC code(s). "
                "This does not establish that no relevant prior art exists in "
                "the full corpus."
            )

        return final_results, analysis
