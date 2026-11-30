"""High-Performance Hybrid AI Patent Retrieval Engine.

Combines:
1. Okapi BM25 Lexical Retrieval with patent domain tokenization & stopword filtering
2. Dense Semantic Search using Sentence Transformers (with disk embedding caching)
3. Section-Aware Multi-Field Retrieval (Title, Abstract, Description, Claims) with configurable weights
4. Advanced Fusion: Configurable Convex Combination & Weighted Reciprocal Rank Fusion (RRF)
5. Two-Stage Cross-Encoder Neural Re-Ranking with tokenizer-aware truncation
6. Strict IPC / CPC classification filtering (no silent fallback to unfiltered results)
7. Patent family detection & post-rerank family deduplication
8. Preliminary Prior-Art Collision-Risk Indicator & Keyword Differential Analysis (non-legal)
9. 2D Semantic Landscape Projection (PCA) for interactive visualization
"""

import hashlib
import os
import re
import time
from typing import Dict, List, Optional, Tuple

# Enable offline model loading for instant startup when cached locally
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.decomposition import PCA

# Patent-specific legal and boilerplate stopwords
PATENT_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
    "can", "did", "do", "does", "doing", "don", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once", "only",
    "or", "other", "our", "ours", "ourselves", "out", "over", "own", "s", "same", "she", "should",
    "so", "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then",
    "there", "these", "they", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "you", "your", "yours", "yourself", "yourselves",
    # Patent boilerplates
    "wherein", "said", "comprising", "comprises", "thereof", "therein", "configured", "substantially",
    "plurality", "apparatus", "method", "system", "embodiment", "embodiments", "claim", "claims",
    "respective", "predetermined", "operable", "disclosed", "according", "coupled", "provided",
    "associated", "includes", "including", "portion", "surface", "first", "second", "third", "one"
}

PATENT_SECTIONS = ("title", "abstract", "description", "claims")
DEFAULT_SECTION_WEIGHTS: Dict[str, float] = {
    "title": 0.25,
    "abstract": 0.35,
    "description": 0.15,
    "claims": 0.25,
}
OPTIONAL_METADATA_COLUMNS = (
    "description",
    "claims",
    "ipc_section",
    "cpc_class",
    "family_id",
    "filing_date",
    "assignee",
    "inventor",
    "source_url",
    "data_provenance",
)


def patent_tokenize(text: str) -> List[str]:
    """Tokenize patent text, lowercasing, stripping punctuation, and filtering patent stopwords."""
    if text is None:
        return []
    words = re.findall(r"\b[a-zA-Z][a-zA-Z0-9_\-]{2,}\b", str(text).lower())
    return [w for w in words if w not in PATENT_STOPWORDS]


def minmax_scale(scores: np.ndarray) -> np.ndarray:
    """Normalize score vector to [0, 1] range."""
    if len(scores) == 0:
        return scores
    lo, hi = float(np.min(scores)), float(np.max(scores))
    if hi > lo:
        return (scores - lo) / (hi - lo)
    return np.zeros_like(scores, dtype=np.float32)


def validate_section_weights(section_weights: Optional[Dict[str, float]]) -> Dict[str, float]:
    """Validate and normalize section weight configuration."""
    if section_weights is None:
        return dict(DEFAULT_SECTION_WEIGHTS)
    cleaned: Dict[str, float] = {}
    for sec in PATENT_SECTIONS:
        val = float(section_weights.get(sec, 0.0))
        if val < 0.0:
            raise ValueError(f"Section weight for '{sec}' must be non-negative, got {val}")
        cleaned[sec] = val
    total = sum(cleaned.values())
    if total <= 0.0:
        raise ValueError("At least one section weight must be strictly positive.")
    return {sec: val / total for sec, val in cleaned.items()}


def normalize_cpc_code(code: str) -> str:
    """Normalize CPC/IPC codes by stripping spaces and uppercasing (e.g., 'G06N 3/08' -> 'G06N3/08')."""
    return re.sub(r"\s+", "", str(code or "").upper())


def derive_patent_family_id(row: Dict) -> str:
    """Resolve explicit family_id or derive a conservative family identifier without fabricating metadata.

    Priority:
    1. Explicit `family_id` or `application_id` column if non-empty.
    2. Explicit `base_patent_id` (used for synthetic demonstration variants).
    3. Publication number base (stripping trailing kind code like A1/B1/B2 on standard patent numbers).
    4. Exact `patent_id` (ensuring unrelated patents are never merged).
    """
    explicit = str(row.get("family_id") or "").strip()
    if explicit:
        return explicit

    app_id = str(row.get("application_id") or "").strip()
    if app_id:
        return f"APP:{app_id}"

    base_pid = str(row.get("base_patent_id") or "").strip()
    if base_pid:
        return f"FAM:{base_pid}"

    pid = str(row.get("patent_id") or "").strip()
    # Strip standard patent kind code suffix (e.g., US10872291B2 -> US10872291)
    m = re.match(r"^([A-Z]{2}\d{5,})(?:[A-Z]\d?)?$", pid.upper())
    if m:
        return m.group(1)
    return pid or "UNKNOWN_FAMILY"


class HybridPatentSearch:
    """Enterprise-grade Hybrid Search Engine for Patent Prior-Art Retrieval."""

    REQUIRED_COLUMNS = {"patent_id", "title", "abstract"}

    def __init__(
        self,
        csv_path: str,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir: str = "cache",
        enable_cross_encoder: bool = True,
        index_sections: bool = True,
    ):
        self.csv_path = csv_path
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.enable_cross_encoder = enable_cross_encoder
        self.index_sections = index_sections

        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Patent dataset not found at: {csv_path}")

        self.patents = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        missing = self.REQUIRED_COLUMNS - set(self.patents.columns)
        if missing:
            raise ValueError(f"Dataset missing required columns: {sorted(missing)}")
        if self.patents.empty:
            raise ValueError("Dataset contains no records.")

        # Preserve empty string when optional metadata is absent; never fabricate IPC/CPC defaults.
        for col in OPTIONAL_METADATA_COLUMNS:
            if col not in self.patents.columns:
                self.patents[col] = ""
            else:
                self.patents[col] = self.patents[col].astype(str).str.strip()

        # Clean string columns for all sections
        for sec in PATENT_SECTIONS:
            self.patents[sec] = self.patents[sec].astype(str).str.strip()

        # Populate normalized family_id and normalized CPC code for fast filtering & deduplication
        self.patents["family_id"] = [
            derive_patent_family_id(row) for row in self.patents.to_dict(orient="records")
        ]
        self.patents["_cpc_norm"] = self.patents["cpc_class"].map(normalize_cpc_code)

        # Rich text concatenation for full document indexing
        self.patents["text"] = (
            self.patents["title"]
            + ". "
            + self.patents["abstract"]
            + np.where(
                self.patents["description"] != "",
                ". Description: " + self.patents["description"],
                "",
            )
            + np.where(
                self.patents["claims"] != "",
                ". Claims: " + self.patents["claims"],
                "",
            )
        )

        # 1. Okapi BM25 Whole-Document & Section-Level Index Initialization
        self.tokenized_corpus = [patent_tokenize(doc) for doc in self.patents["text"]]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        self._bm25_filter_cache: Dict[Tuple[str, str, str], Tuple[np.ndarray, BM25Okapi]] = {}

        self.section_tokenized: Dict[str, List[List[str]]] = {}
        self.section_bm25: Dict[str, Optional[BM25Okapi]] = {}
        self.active_sections: Dict[str, bool] = {}

        for sec in PATENT_SECTIONS:
            non_empty = bool((self.patents[sec] != "").any())
            self.active_sections[sec] = non_empty
            toks = [patent_tokenize(doc) for doc in self.patents[sec]]
            self.section_tokenized[sec] = toks
            # Avoid BM25 zero-division on completely empty section columns
            has_tokens = any(len(t) > 0 for t in toks)
            self.section_bm25[sec] = BM25Okapi(toks) if has_tokens else None

        # 2. Dense Semantic Model Initialization & Caching
        try:
            self.model = SentenceTransformer(model_name)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load SentenceTransformer model '{model_name}'. "
                f"If running offline, verify the model is cached locally or stored at a local path. Error: {exc}"
            ) from exc

        self._query_emb_cache: Dict[str, np.ndarray] = {}
        self.embeddings = self._get_or_compute_embeddings("whole", self.patents["text"].tolist())

        self.section_embeddings: Dict[str, Optional[np.ndarray]] = {}
        if self.index_sections:
            for sec in PATENT_SECTIONS:
                if self.active_sections[sec]:
                    self.section_embeddings[sec] = self._get_or_compute_embeddings(
                        f"sec_{sec}", self.patents[sec].tolist()
                    )
                else:
                    self.section_embeddings[sec] = None

        # 3. Cross-Encoder Re-ranker (loaded lazily on demand)
        self._cross_encoder = None
        if enable_cross_encoder:
            try:
                self._cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            except Exception as e:
                print(f"Notice: CrossEncoder lazy load deferred: {e}")

        # 4. Compute 2D Semantic Coordinates for Landscape Map
        self._compute_landscape_coordinates()

    def get_corpus_provenance_summary(self) -> Dict:
        """Summarize provenance, synthetic flags, unique families, and metadata completeness."""
        total = len(self.patents)
        is_syn_col = self.patents.get("is_synthetic")
        ver_col = self.patents.get("metadata_verified")
        synthetic_count = (
            int(is_syn_col.astype(str).str.lower().isin(["true", "1", "yes"]).sum())
            if is_syn_col is not None else 0
        )
        verified_count = (
            int(ver_col.astype(str).str.lower().isin(["true", "1", "yes"]).sum())
            if ver_col is not None else 0
        )
        provenance_values = sorted(
            {p for p in self.patents["data_provenance"].astype(str).tolist() if p.strip()}
        )
        return {
            "total_records": total,
            "unique_families": int(self.patents["family_id"].nunique()),
            "synthetic_records": synthetic_count,
            "verified_metadata_records": verified_count,
            "ipc_populated_pct": round(float((self.patents["ipc_section"] != "").mean() * 100), 1),
            "cpc_populated_pct": round(float((self.patents["cpc_class"] != "").mean() * 100), 1),
            "claims_populated_pct": round(float((self.patents["claims"] != "").mean() * 100), 1),
            "provenance_sources": provenance_values,
        }

    def _get_cache_key(self, tag: str) -> str:
        """Create unique cache identifier based on file modification, section tag, and model name."""
        mtime = str(os.path.getmtime(self.csv_path))
        key_str = f"{self.csv_path}_{mtime}_{self.model_name}_{len(self.patents)}_{tag}"
        return hashlib.md5(key_str.encode()).hexdigest()

    def _get_or_compute_embeddings(self, tag: str, texts: List[str]) -> np.ndarray:
        """Load embeddings from disk cache if present, else compute and save."""
        os.makedirs(self.cache_dir, exist_ok=True)
        cache_file = os.path.join(self.cache_dir, f"emb_{self._get_cache_key(tag)}.npy")

        if os.path.exists(cache_file):
            try:
                arr = np.load(cache_file)
                if len(arr) == len(texts):
                    return arr
            except Exception:
                pass

        embeddings = self.model.encode(
            texts,
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        np.save(cache_file, embeddings)
        return embeddings

    def encode_query(self, query_text: str) -> np.ndarray:
        """Encode a query string with an in-memory cache for fast repeated evaluations."""
        clean = str(query_text).strip()
        if clean not in self._query_emb_cache:
            if len(self._query_emb_cache) > 4096:
                self._query_emb_cache.clear()
            emb = self.model.encode([clean], normalize_embeddings=True, show_progress_bar=False)[0]
            self._query_emb_cache[clean] = emb.astype(np.float32)
        return self._query_emb_cache[clean]

    def _compute_landscape_coordinates(self):
        """Project patent dense embeddings to 2D using PCA for interactive landscape mapping."""
        if len(self.patents) < 2:
            self.patents["pca_x"] = 0.0
            self.patents["pca_y"] = 0.0
            self.pca = None
            return

        n_components = min(2, len(self.patents), self.embeddings.shape[1])
        self.pca = PCA(n_components=n_components, random_state=42)
        coords = self.pca.fit_transform(self.embeddings)

        self.patents["pca_x"] = coords[:, 0]
        self.patents["pca_y"] = coords[:, 1] if coords.shape[1] > 1 else 0.0

    def _get_filtered_indices(
        self,
        ipc_filter: Optional[str] = None,
        cpc_filter: Optional[str] = None,
    ) -> np.ndarray:
        """Return matching row indices for IPC and/or CPC filters without falling back to unfiltered rows."""
        mask = pd.Series(True, index=self.patents.index)

        ipc_clean = str(ipc_filter or "").strip()
        if ipc_clean and ipc_clean.lower() not in ("all", "all domains"):
            ipc_col = self.patents["ipc_section"].astype(str)
            if len(ipc_clean) == 1 and ipc_clean.isalpha():
                letter = ipc_clean.upper()
                ipc_match = ipc_col.str.upper().str.startswith(letter) | self.patents["_cpc_norm"].str.startswith(letter)
            else:
                ipc_match = ipc_col.str.contains(ipc_clean, case=False, regex=False, na=False)
                # Also match single-letter prefix if filter starts with "X - ..."
                prefix_m = re.match(r"^([A-HY])\s*-", ipc_clean.upper())
                if prefix_m:
                    ipc_match = ipc_match | self.patents["_cpc_norm"].str.startswith(prefix_m.group(1))
            mask = mask & ipc_match

        cpc_clean = str(cpc_filter or "").strip()
        if cpc_clean and cpc_clean.lower() not in ("all", "all cpcs", "all classes"):
            tokens = [normalize_cpc_code(tok) for tok in re.split(r"[,;]+", cpc_clean) if normalize_cpc_code(tok)]
            if tokens:
                cpc_match = pd.Series(False, index=self.patents.index)
                for tok in tokens:
                    cpc_match = cpc_match | self.patents["_cpc_norm"].str.startswith(tok) | self.patents["_cpc_norm"].str.contains(tok, regex=False, na=False)
                mask = mask & cpc_match

        return np.where(mask.to_numpy())[0]

    def _score_bm25(
        self,
        query_tokens: List[str],
        scope_key: str,
        indices: np.ndarray,
        ipc_filter: Optional[str],
        cpc_filter: Optional[str] = None,
    ) -> np.ndarray:
        """Compute normalized BM25 scores using prebuilt or cached subset indices."""
        n_docs = len(indices)
        if not query_tokens or n_docs == 0:
            return np.zeros(n_docs, dtype=np.float32)

        is_full = n_docs == len(self.patents)
        if scope_key == "whole":
            base_bm25 = self.bm25
            base_tokens = self.tokenized_corpus
        else:
            base_bm25 = self.section_bm25.get(scope_key)
            base_tokens = self.section_tokenized.get(scope_key, [])
            if base_bm25 is None:
                return np.zeros(n_docs, dtype=np.float32)

        if is_full:
            raw = np.array(base_bm25.get_scores(query_tokens), dtype=np.float32)
        else:
            cache_key = (scope_key, str(ipc_filter or ""), str(cpc_filter or ""))
            if cache_key not in self._bm25_filter_cache:
                sub_toks = [base_tokens[i] for i in indices]
                if not any(len(t) > 0 for t in sub_toks):
                    return np.zeros(n_docs, dtype=np.float32)
                self._bm25_filter_cache[cache_key] = (indices, BM25Okapi(sub_toks))
            _, bm25_sub = self._bm25_filter_cache[cache_key]
            raw = np.array(bm25_sub.get_scores(query_tokens), dtype=np.float32)

        return minmax_scale(raw)

    def _build_cross_encoder_pair(self, query_str: str, doc_text: str) -> List[str]:
        """Truncate query and document pairs using the Cross-Encoder tokenizer's token budget."""
        doc_clean = str(doc_text or "").strip()
        tokenizer = getattr(self._cross_encoder, "tokenizer", None)
        if tokenizer is None:
            # Word-boundary fallback when tokenizer is unavailable
            q_words = query_str.split()[:120]
            d_words = doc_clean.split()[:350]
            return [" ".join(q_words), " ".join(d_words)]

        raw_max_len = getattr(self._cross_encoder, "max_length", None) or getattr(tokenizer, "model_max_length", 512)
        try:
            max_len = int(raw_max_len)
        except (TypeError, ValueError):
            max_len = 512
        if max_len <= 0 or max_len > 4096:
            max_len = 512

        q_ids = tokenizer.encode(query_str, add_special_tokens=False)
        d_ids = tokenizer.encode(doc_clean, add_special_tokens=False)

        # Reserve 3 special tokens ([CLS], [SEP], [SEP]) and cap query so document keeps majority of window
        num_special = 3
        avail_tokens = max(2, max_len - num_special)
        max_q_tokens = min(len(q_ids), max(1, avail_tokens // 3))
        q_ids_trunc = q_ids[:max_q_tokens]
        doc_budget = max(1, avail_tokens - len(q_ids_trunc))
        d_ids_trunc = d_ids[:doc_budget]

        q_trunc = tokenizer.decode(q_ids_trunc, skip_special_tokens=True).strip() or query_str
        d_trunc = tokenizer.decode(d_ids_trunc, skip_special_tokens=True).strip() or doc_clean
        return [q_trunc, d_trunc]

    @staticmethod
    def _deduplicate_by_family(ranked_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """Keep the highest-ranked representative per patent family while recording collapsed siblings."""
        if ranked_df.empty or "family_id" not in ranked_df.columns:
            return ranked_df, {"families_collapsed": 0, "unique_families_returned": len(ranked_df)}

        seen_families: Dict[str, int] = {}
        kept_rows: List[Dict] = []
        collapsed_lists: Dict[str, List[str]] = {}

        for row in ranked_df.to_dict(orient="records"):
            fam = str(row.get("family_id") or row.get("patent_id") or "").strip()
            pid = str(row.get("patent_id") or "").strip()
            if fam not in seen_families:
                seen_families[fam] = len(kept_rows)
                collapsed_lists[fam] = []
                row["family_size"] = 1
                row["collapsed_family_members"] = ""
                kept_rows.append(row)
            else:
                collapsed_lists[fam].append(pid)
                rep_idx = seen_families[fam]
                kept_rows[rep_idx]["family_size"] = 1 + len(collapsed_lists[fam])
                kept_rows[rep_idx]["collapsed_family_members"] = ", ".join(collapsed_lists[fam][:5])

        dedup_df = pd.DataFrame(kept_rows)
        collapsed_total = len(ranked_df) - len(dedup_df)
        return dedup_df, {
            "families_collapsed": int(collapsed_total),
            "unique_families_returned": int(len(dedup_df)),
        }

    def _fuse_scores(
        self,
        bm25_norm: np.ndarray,
        sem_norm: np.ndarray,
        mode: str,
        lexical_weight: float,
        rrf_k: int,
        rrf_lexical_weight: float,
    ) -> np.ndarray:
        """Combine lexical and semantic score vectors using the requested fusion strategy."""
        semantic_weight = 1.0 - lexical_weight
        if mode == "lexical_only":
            return bm25_norm
        if mode == "semantic_only":
            return sem_norm
        if mode in ("hybrid_rrf", "rrf_rerank"):
            k = max(1, int(rrf_k))
            w_lex = float(np.clip(rrf_lexical_weight, 0.0, 1.0))
            w_sem = 1.0 - w_lex
            # Convert scores to 1-based dense ranks (deterministic tie-break)
            r_lex = np.argsort(-bm25_norm, kind="mergesort")
            ranks_lex = np.empty_like(r_lex)
            ranks_lex[r_lex] = np.arange(1, len(r_lex) + 1)

            r_sem = np.argsort(-sem_norm, kind="mergesort")
            ranks_sem = np.empty_like(r_sem)
            ranks_sem[r_sem] = np.arange(1, len(r_sem) + 1)

            rrf_scores = (w_lex / (k + ranks_lex)) + (w_sem / (k + ranks_sem))
            return minmax_scale(rrf_scores)

        # Default: Convex Combination (Calibrated Weighted Min-Max Fusion)
        return (lexical_weight * bm25_norm) + (semantic_weight * sem_norm)

    def compute_section_scores(
        self,
        query_str: str,
        indices: np.ndarray,
        ipc_filter: Optional[str] = None,
        cpc_filter: Optional[str] = None,
        section_weights: Optional[Dict[str, float]] = None,
        section_queries: Optional[Dict[str, str]] = None,
        lexical_weight: float = 0.5,
        mode: str = "hybrid_weighted",
        rrf_k: int = 60,
        rrf_lexical_weight: float = 0.5,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
        """Compute individual section-level scores and weighted combined score."""
        weights = validate_section_weights(section_weights)
        n_docs = len(indices)

        # Normalize effective weights over sections active in the corpus
        active_weight_sum = sum(weights[s] for s in PATENT_SECTIONS if self.active_sections.get(s, False))
        if active_weight_sum <= 0:
            effective_weights = dict(weights)
        else:
            effective_weights = {
                s: (weights[s] / active_weight_sum if self.active_sections.get(s, False) else 0.0)
                for s in PATENT_SECTIONS
            }

        section_combined: Dict[str, np.ndarray] = {}
        agg_lex = np.zeros(n_docs, dtype=np.float32)
        agg_sem = np.zeros(n_docs, dtype=np.float32)
        agg_fused = np.zeros(n_docs, dtype=np.float32)

        for sec in PATENT_SECTIONS:
            w = effective_weights[sec]
            if not self.active_sections.get(sec, False) or self.section_embeddings.get(sec) is None:
                section_combined[sec] = np.zeros(n_docs, dtype=np.float32)
                continue

            sec_q = (section_queries or {}).get(sec, "").strip() or query_str
            sec_tokens = patent_tokenize(sec_q)
            bm25_sec = self._score_bm25(sec_tokens, sec, indices, ipc_filter, cpc_filter)

            q_emb = self.encode_query(sec_q)
            sec_embs = self.section_embeddings[sec][indices]
            cos_sim = sec_embs @ q_emb
            sem_sec = np.clip((cos_sim + 1.0) / 2.0, 0.0, 1.0).astype(np.float32)

            # Zero out scores for rows where this specific patent has empty section text
            non_empty_mask = (self.patents[sec].iloc[indices].values != "").astype(np.float32)
            bm25_sec = bm25_sec * non_empty_mask
            sem_sec = sem_sec * non_empty_mask

            fused_sec = self._fuse_scores(bm25_sec, sem_sec, mode, lexical_weight, rrf_k, rrf_lexical_weight)
            section_combined[sec] = fused_sec

            agg_lex += w * bm25_sec
            agg_sem += w * sem_sec
            agg_fused += w * fused_sec

        return section_combined, agg_lex, agg_sem, agg_fused, effective_weights

    def search(
        self,
        query: str,
        top_k: int = 5,
        lexical_weight: float = 0.5,
        mode: str = "hybrid_weighted",  # 'hybrid_weighted', 'hybrid_rrf', 'neural_rerank', 'rrf_rerank', 'semantic_only', 'lexical_only'
        ipc_filter: Optional[str] = None,
        cpc_filter: Optional[str] = None,
        top_candidates_for_rerank: int = 20,
        retrieval_scope: str = "whole_document",  # 'whole_document' or 'section_aware'
        section_weights: Optional[Dict[str, float]] = None,
        section_queries: Optional[Dict[str, str]] = None,
        rrf_k: int = 60,
        rrf_lexical_weight: float = 0.5,
        rerank_blend_alpha: float = 0.3,
        include_section_scores: bool = False,
        deduplicate_families: bool = True,
    ) -> Tuple[pd.DataFrame, Dict]:
        """Execute patent retrieval across lexical, dense semantic, and section-aware modalities."""
        start_t = time.perf_counter()
        query_str = str(query or "").strip()
        if not query_str:
            return pd.DataFrame(), {}

        if not (0.0 <= lexical_weight <= 1.0):
            raise ValueError(f"lexical_weight must be in [0, 1], got {lexical_weight}")
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        if retrieval_scope not in ("whole_document", "section_aware"):
            raise ValueError(f"Invalid retrieval_scope '{retrieval_scope}'. Use 'whole_document' or 'section_aware'.")

        indices = self._get_filtered_indices(ipc_filter=ipc_filter, cpc_filter=cpc_filter)
        query_tokens = patent_tokenize(query_str)
        query_emb = self.encode_query(query_str)
        effective_weights = validate_section_weights(section_weights)

        # Strict empty-result handling when IPC/CPC filter matches zero patents
        if len(indices) == 0:
            empty_df = self.patents.iloc[0:0].copy()
            for col in ("lexical_score", "semantic_score", "hybrid_score", "rerank_score"):
                empty_df[col] = pd.Series(dtype=float)
            novelty_analysis = self._analyze_prior_art_collision(query_tokens, empty_df)
            novelty_analysis.update({
                "elapsed_ms": round((time.perf_counter() - start_t) * 1000.0, 2),
                "retrieval_scope": retrieval_scope,
                "section_weights": effective_weights,
                "filtered_count": 0,
                "filter_matched": False,
                "ipc_filter": ipc_filter,
                "cpc_filter": cpc_filter,
                "families_collapsed": 0,
                "deduplicate_families": deduplicate_families,
                "query_coords": [0.0, 0.0],
            })
            return empty_df, novelty_analysis

        filtered_patents = self.patents.iloc[indices].copy().reset_index(drop=True)
        filtered_embeddings = self.embeddings[indices]
        section_scores_dict: Optional[Dict[str, np.ndarray]] = None

        if retrieval_scope == "section_aware":
            (
                section_scores_dict,
                bm25_norm,
                sem_norm,
                final_scores,
                effective_weights,
            ) = self.compute_section_scores(
                query_str=query_str,
                indices=indices,
                ipc_filter=ipc_filter,
                cpc_filter=cpc_filter,
                section_weights=section_weights,
                section_queries=section_queries,
                lexical_weight=lexical_weight,
                mode=mode,
                rrf_k=rrf_k,
                rrf_lexical_weight=rrf_lexical_weight,
            )
            if mode in ("hybrid_rrf", "rrf_rerank"):
                final_scores = self._fuse_scores(
                    bm25_norm, sem_norm, "hybrid_rrf", lexical_weight, rrf_k, rrf_lexical_weight
                )
        else:
            bm25_norm = self._score_bm25(query_tokens, "whole", indices, ipc_filter, cpc_filter)
            cos_sim = filtered_embeddings @ query_emb
            sem_norm = np.clip((cos_sim + 1.0) / 2.0, 0.0, 1.0).astype(np.float32)
            final_scores = self._fuse_scores(
                bm25_norm, sem_norm, mode, lexical_weight, rrf_k, rrf_lexical_weight
            )
            if include_section_scores and self.index_sections:
                section_scores_dict, _, _, _, effective_weights = self.compute_section_scores(
                    query_str=query_str,
                    indices=indices,
                    ipc_filter=ipc_filter,
                    cpc_filter=cpc_filter,
                    section_weights=section_weights,
                    section_queries=section_queries,
                    lexical_weight=lexical_weight,
                    mode=mode,
                    rrf_k=rrf_k,
                    rrf_lexical_weight=rrf_lexical_weight,
                )

        filtered_patents["lexical_score"] = np.round(bm25_norm, 4)
        filtered_patents["semantic_score"] = np.round(sem_norm, 4)
        filtered_patents["hybrid_score"] = np.round(final_scores, 4)
        filtered_patents["rerank_score"] = filtered_patents["hybrid_score"]

        if section_scores_dict is not None:
            for sec in PATENT_SECTIONS:
                filtered_patents[f"{sec}_score"] = np.round(section_scores_dict[sec], 4)

        # 4. Optional Two-Stage Cross-Encoder Neural Re-Ranking with tokenizer-aware truncation
        ranked_all = filtered_patents.sort_values("hybrid_score", ascending=False).reset_index(drop=True)
        if mode in ("neural_rerank", "rrf_rerank") and self._cross_encoder is not None and len(ranked_all) > 1:
            candidate_k = min(len(ranked_all), max(1, int(top_candidates_for_rerank)))
            candidates = ranked_all.head(candidate_k).copy()
            tail = ranked_all.iloc[candidate_k:].copy()

            pairs = [self._build_cross_encoder_pair(query_str, doc_text) for doc_text in candidates["text"]]
            try:
                ce_logits = self._cross_encoder.predict(pairs, show_progress_bar=False)
                ce_norm = minmax_scale(np.array(ce_logits, dtype=np.float32))
                candidates["rerank_score"] = np.round(ce_norm, 4)
                blend_a = float(np.clip(rerank_blend_alpha, 0.0, 1.0))
                candidates["hybrid_score"] = np.round(
                    blend_a * candidates["hybrid_score"].values + (1.0 - blend_a) * ce_norm, 4
                )
                candidates = candidates.sort_values("hybrid_score", ascending=False)
                ranked_all = pd.concat([candidates, tail], ignore_index=True)
            except Exception as e:
                print(f"Cross-encoder re-ranking fallback: {e}")

        # 5. Post-Reranking Patent Family Deduplication
        family_stats = {"families_collapsed": 0, "unique_families_returned": len(ranked_all)}
        if deduplicate_families:
            ranked_all, family_stats = self._deduplicate_by_family(ranked_all)

        results = ranked_all.head(max(1, int(top_k))).reset_index(drop=True)

        elapsed_ms = round((time.perf_counter() - start_t) * 1000.0, 2)

        # 6. Preliminary Prior-Art Collision-Risk Assessment & Keyword Differential Analysis
        novelty_analysis = self._analyze_prior_art_collision(query_tokens, results)
        novelty_analysis["elapsed_ms"] = elapsed_ms
        novelty_analysis["retrieval_scope"] = retrieval_scope
        novelty_analysis["section_weights"] = effective_weights
        novelty_analysis["filtered_count"] = int(len(indices))
        novelty_analysis["filter_matched"] = True
        novelty_analysis["ipc_filter"] = ipc_filter
        novelty_analysis["cpc_filter"] = cpc_filter
        novelty_analysis["deduplicate_families"] = deduplicate_families
        novelty_analysis["families_collapsed"] = family_stats["families_collapsed"]

        # 7. Query Landscape Projection Coordinates
        query_coords = [0.0, 0.0]
        if self.pca is not None:
            try:
                q_proj = self.pca.transform([query_emb])[0]
                query_coords = [float(q_proj[0]), float(q_proj[1]) if len(q_proj) > 1 else 0.0]
            except Exception:
                pass
        novelty_analysis["query_coords"] = query_coords

        return results, novelty_analysis

    def _analyze_prior_art_collision(self, query_tokens: List[str], top_results: pd.DataFrame) -> Dict:
        """Compute Preliminary Prior-Art Collision-Risk Indicator and Keyword Saliency Breakdown.

        NOTE: This indicator measures textual/semantic retrieval similarity against the indexed collection.
        It is NOT a legally binding determination of patent novelty or patentability.
        """
        disclaimer_text = (
            "Preliminary algorithmic similarity indicator only. This metric reflects lexical and embedding "
            "proximity to documents in the indexed dataset and does NOT constitute a legal determination of "
            "patent novelty, non-obviousness, or patentability under 35 U.S.C. §§ 102/103 or EPC Art. 54/56."
        )
        if top_results.empty:
            return {
                "risk_score": 0.0,
                "risk_label": "Low Document Overlap in Indexed Collection",
                "risk_color": "#10B981",
                "summary": "No matching prior-art records found in the indexed corpus.",
                "disclaimer": disclaimer_text,
                "overlapping_keywords": [],
                "distinctive_novel_keywords": [],
            }

        max_score = float(top_results["hybrid_score"].iloc[0])
        avg_top3 = float(top_results["hybrid_score"].head(3).mean())
        risk_score = round(min(100.0, (max_score * 0.7 + avg_top3 * 0.3) * 100), 1)

        if risk_score >= 70.0:
            risk_label = "Elevated Prior-Art Similarity (High Potential Collision Risk)"
            risk_color = "#EF4444"
            summary = "Substantial lexical and semantic overlap found. Key inventive concepts closely track existing disclosures."
        elif risk_score >= 40.0:
            risk_label = "Moderate Thematic Overlap (Claim Refinement Advised)"
            risk_color = "#F59E0B"
            summary = "Related technologies identified. Invention contains distinctive features but shares underlying foundational architecture."
        else:
            risk_label = "Low Document Overlap in Indexed Collection"
            risk_color = "#10B981"
            summary = "Low textual overlap against indexed patents. Distinctive technical terminology and claim boundaries detected."

        top_doc_text = top_results["text"].iloc[0]
        doc_tokens = set(patent_tokenize(top_doc_text))
        q_token_set = set(query_tokens)

        overlapping = sorted(list(q_token_set.intersection(doc_tokens)))[:10]
        distinctive_novel = sorted(list(q_token_set - doc_tokens))[:10]

        return {
            "risk_score": risk_score,
            "risk_label": risk_label,
            "risk_color": risk_color,
            "summary": summary,
            "disclaimer": disclaimer_text,
            "overlapping_keywords": overlapping,
            "distinctive_novel_keywords": distinctive_novel,
            "top_match_id": str(top_results["patent_id"].iloc[0]),
            "top_match_title": str(top_results["title"].iloc[0]),
        }

    # Alias for backward compatibility
    _analyze_novelty = _analyze_prior_art_collision
