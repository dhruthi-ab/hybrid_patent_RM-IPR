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
    "family_id_source",
    "family_id_verified",
    "priority_date",
    "priority_date_status",
    "filing_date",
    "publication_date",
    "assignee",
    "inventor",
    "cited_patents",
    "cited_by_patents",
    "citation_source",
    "citations_verified",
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


def parse_cpc_hierarchy(code: str) -> Dict[str, str]:
    """Parse a CPC/IPC symbol into hierarchical components (section, class, subclass, group, subgroup)."""
    norm = normalize_cpc_code(code)
    if not norm:
        return {"section": "", "class": "", "subclass": "", "group": "", "subgroup": "", "normalized": ""}
    m = re.match(r"^([A-HY])(\d{2})?([A-Z])?(?:(\d+)(?:/(\d+))?)?", norm)
    if not m:
        return {"section": norm[:1] if norm[0].isalpha() else "", "class": "", "subclass": "", "group": "", "subgroup": "", "normalized": norm}
    sec = m.group(1) or ""
    cls = f"{sec}{m.group(2)}" if m.group(2) else ""
    subcls = f"{cls}{m.group(3)}" if (cls and m.group(3)) else ""
    grp = f"{subcls}{m.group(4)}" if (subcls and m.group(4)) else ""
    subgrp = f"{grp}/{m.group(5)}" if (grp and m.group(5)) else ""
    return {
        "section": sec,
        "class": cls,
        "subclass": subcls,
        "group": grp,
        "subgroup": subgrp,
        "normalized": norm,
    }


def matches_cpc_hierarchy(doc_cpc: str, filter_token: str, match_mode: str = "hierarchical") -> bool:
    """Match doc_cpc against filter_token using exact or hierarchical CPC/IPC boundary matching."""
    f_norm = normalize_cpc_code(filter_token)
    d_norm = normalize_cpc_code(doc_cpc)
    if not f_norm or not d_norm:
        return False
    if match_mode == "exact":
        return d_norm == f_norm

    d_parts = parse_cpc_hierarchy(d_norm)
    f_parts = parse_cpc_hierarchy(f_norm)

    if f_parts["subgroup"]:
        return d_norm == f_parts["subgroup"] or d_norm.startswith(f_parts["subgroup"])
    if f_parts["group"]:
        return d_parts["group"] == f_parts["group"]
    if f_parts["subclass"]:
        return d_parts["subclass"] == f_parts["subclass"]
    if f_parts["class"]:
        return d_parts["class"] == f_parts["class"]
    if f_parts["section"]:
        return d_parts["section"] == f_parts["section"]
    return d_norm.startswith(f_norm)


def compute_classification_boost_factor(doc_cpc: str, doc_ipc: str, target_codes: List[str]) -> float:
    """Return hierarchical classification match strength in [0.0, 1.0] for optional ranking boost."""
    d_norm = normalize_cpc_code(doc_cpc)
    d_parts = parse_cpc_hierarchy(d_norm)
    ipc_letter = ""
    m_ipc = re.match(r"^([A-HY])\b", str(doc_ipc or "").strip().upper())
    if m_ipc:
        ipc_letter = m_ipc.group(1)

    best = 0.0
    for tok in target_codes:
        t_norm = normalize_cpc_code(tok)
        if not t_norm:
            continue
        t_parts = parse_cpc_hierarchy(t_norm)
        if d_norm and d_norm == t_norm:
            best = max(best, 1.0)
        elif d_parts["subgroup"] and t_parts["subgroup"] and d_parts["subgroup"] == t_parts["subgroup"]:
            best = max(best, 1.0)
        elif d_parts["group"] and t_parts["group"] and d_parts["group"] == t_parts["group"]:
            best = max(best, 0.8)
        elif d_parts["subclass"] and t_parts["subclass"] and d_parts["subclass"] == t_parts["subclass"]:
            best = max(best, 0.65)
        elif d_parts["class"] and t_parts["class"] and d_parts["class"] == t_parts["class"]:
            best = max(best, 0.45)
        elif (d_parts["section"] and t_parts["section"] and d_parts["section"] == t_parts["section"]) or (
            ipc_letter and t_parts["section"] and ipc_letter == t_parts["section"]
        ):
            best = max(best, 0.25)
    return best


def parse_iso_date_str(val: Optional[str]) -> Optional[str]:
    """Normalize YYYY-MM-DD date strings; return None when missing or malformed."""
    raw = str(val or "").strip()
    if not raw:
        return None
    m = re.match(r"^(\d{4}-\d{2}-\d{2})", raw)
    if m:
        return m.group(1)
    m_yr = re.match(r"^(\d{4})$", raw)
    if m_yr:
        return f"{m_yr.group(1)}-01-01"
    return None


def derive_patent_family_with_source(row: Dict) -> Tuple[str, str]:
    """Resolve patent family key and its provenance source without mislabeling fallbacks as authoritative."""
    existing_src = str(row.get("family_id_source") or "").strip()
    for col_name, src_tag in (
        ("docdb_family_id", "docdb_family_id"),
        ("inpadoc_family_id", "inpadoc_family_id"),
        ("simple_family_id", "simple_family_id"),
        ("patent_family_id", "patent_family_id"),
        ("family_id", existing_src if existing_src and existing_src != "unavailable" else "explicit_family_id"),
    ):
        val = str(row.get(col_name) or "").strip()
        if val:
            return val, src_tag

    for col_name, prefix, tag in (
        ("priority_number", "PRI", "fallback_priority_number"),
        ("earliest_priority_number", "PRI", "fallback_priority_number"),
    ):
        val = str(row.get(col_name) or "").strip()
        if val:
            return f"{prefix}:{val}", tag

    base_pid = str(row.get("base_patent_id") or "").strip()
    if base_pid:
        return f"FAM:{base_pid}", "base_patent_id"

    pid = str(row.get("patent_id") or "").strip()
    m = re.match(r"^([A-Z]{2}\d{5,})(?:[A-Z]\d?)?$", pid.upper())
    if m:
        return m.group(1), "fallback_publication_root"
    return (pid or "UNKNOWN_FAMILY"), "unavailable_self_id"


def derive_patent_family_id(row: Dict) -> str:
    """Resolve explicit family_id or derive a conservative family identifier without fabricating metadata."""
    fam_id, _ = derive_patent_family_with_source(row)
    return fam_id


def find_patent_csv_shards(csv_path: str) -> List[str]:
    """Return sorted sharded CSV parts (<stem>_part1.csv, ...) when a large CSV is split for upload."""
    p = str(csv_path)
    stem, ext = os.path.splitext(p)
    if not ext:
        ext = ".csv"
    parent = os.path.dirname(p) or "."
    base_name = os.path.basename(stem)
    pattern = re.compile(rf"^{re.escape(base_name)}_part(\d+){re.escape(ext)}$", re.IGNORECASE)
    if not os.path.isdir(parent):
        return []
    matched: List[Tuple[int, str]] = []
    for fname in os.listdir(parent):
        m = pattern.match(fname)
        if m:
            matched.append((int(m.group(1)), os.path.join(parent, fname)))
    matched.sort(key=lambda item: item[0])
    return [fpath for _, fpath in matched]


def resolve_patent_source_files(csv_path: str) -> List[str]:
    """Resolve an existing CSV, sharded CSV parts (_part1..N.csv), or gzip (.csv.gz) fallback."""
    p = str(csv_path)
    if os.path.exists(p):
        return [p]
    shards = find_patent_csv_shards(p)
    if shards:
        return shards
    if not p.lower().endswith(".gz") and os.path.exists(p + ".gz"):
        return [p + ".gz"]
    return []


def resolve_patent_data_path(csv_path: str) -> str:
    """Return primary existing path (CSV, first shard, or .csv.gz) or original path if missing."""
    files = resolve_patent_source_files(csv_path)
    return files[0] if files else str(csv_path)


def load_patent_csv(csv_path: str) -> pd.DataFrame:
    """Load patent DataFrame seamlessly from CSV, split _part1..N.csv shards, or .csv.gz."""
    files = resolve_patent_source_files(csv_path)
    if not files:
        raise FileNotFoundError(f"Patent dataset not found at: {csv_path}")
    if len(files) == 1:
        return pd.read_csv(files[0], dtype=str, keep_default_na=False)
    frames = [pd.read_csv(fp, dtype=str, keep_default_na=False) for fp in files]
    return pd.concat(frames, ignore_index=True)


class ScalableVectorIndex:
    """Scalable dense vector similarity index supporting exact NumPy, IVF-Flat (k-means inverted file), and optional FAISS."""

    def __init__(
        self,
        embeddings: np.ndarray,
        backend: str = "auto",
        n_clusters: Optional[int] = None,
        n_probe: Optional[int] = None,
        seed: int = 42,
    ):
        t0 = time.perf_counter()
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.n_docs, self.dim = self.embeddings.shape if self.embeddings.ndim == 2 else (0, 0)
        self.seed = int(seed)
        self.centroids: Optional[np.ndarray] = None
        self.cluster_doc_ids: List[np.ndarray] = []
        self._faiss_index = None

        req = str(backend or "auto").strip().lower()
        if req == "auto":
            try:
                import faiss  # type: ignore  # noqa: F401
                req = "faiss_ivf" if self.n_docs >= 2000 else "exact_numpy"
            except ImportError:
                req = "ivf_flat" if self.n_docs >= 4000 else "exact_numpy"

        if req not in ("exact_numpy", "ivf_flat", "faiss_ivf"):
            raise ValueError(f"Invalid vector_index_backend '{backend}'. Use 'auto', 'exact_numpy', 'ivf_flat', or 'faiss_ivf'.")

        self.backend = req
        self.n_clusters = 1
        self.n_probe = 1

        if self.backend == "faiss_ivf" and self.n_docs >= 64:
            try:
                import faiss  # type: ignore
                nlist = n_clusters or max(8, min(512, int(np.sqrt(self.n_docs))))
                nlist = min(nlist, self.n_docs)
                quantizer = faiss.IndexFlatIP(self.dim)
                idx = faiss.IndexIVFFlat(quantizer, self.dim, nlist, faiss.METRIC_INNER_PRODUCT)
                train_sample = self.embeddings[: min(25000, self.n_docs)]
                idx.train(train_sample)
                idx.add(self.embeddings)
                self.n_clusters = int(nlist)
                self.n_probe = int(n_probe or max(4, min(nlist, max(8, nlist // 8))))
                idx.nprobe = self.n_probe
                self._faiss_index = idx
            except Exception:
                self.backend = "ivf_flat"

        if self.backend == "ivf_flat" and self.n_docs >= 64:
            from sklearn.cluster import MiniBatchKMeans

            nlist = n_clusters or max(8, min(256, int(np.sqrt(self.n_docs))))
            nlist = min(nlist, self.n_docs)
            sample_n = min(10000, self.n_docs)
            if sample_n < self.n_docs:
                rng = np.random.default_rng(self.seed)
                sample_idx = rng.choice(self.n_docs, size=sample_n, replace=False)
                train_vecs = self.embeddings[sample_idx]
            else:
                train_vecs = self.embeddings

            km = MiniBatchKMeans(
                n_clusters=nlist,
                batch_size=min(2048, max(256, sample_n // 8)),
                n_init=1,
                max_iter=30,
                random_state=self.seed,
            )
            km.fit(train_vecs)
            cents = km.cluster_centers_.astype(np.float32)
            norms = np.linalg.norm(cents, axis=1, keepdims=True)
            cents = cents / np.maximum(norms, 1e-12)
            self.centroids = cents
            self.n_clusters = int(nlist)
            self.n_probe = int(n_probe or max(4, min(nlist, max(12, nlist // 8))))

            # Assign all documents to nearest centroid in memory-bounded chunks
            labels = np.empty(self.n_docs, dtype=np.int32)
            chunk = 16384
            for start in range(0, self.n_docs, chunk):
                end = min(self.n_docs, start + chunk)
                sims = self.embeddings[start:end] @ cents.T
                labels[start:end] = np.argmax(sims, axis=1).astype(np.int32)

            order = np.argsort(labels, kind="mergesort")
            sorted_labels = labels[order]
            splits = np.searchsorted(sorted_labels, np.arange(nlist + 1))
            self.cluster_doc_ids = [order[splits[c]:splits[c + 1]].astype(np.int32) for c in range(nlist)]

        self.build_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        idx_bytes = 0
        if self.centroids is not None:
            idx_bytes += self.centroids.nbytes
        for arr in self.cluster_doc_ids:
            idx_bytes += arr.nbytes
        self.index_memory_mb = round(idx_bytes / (1024 * 1024), 4)

    def score_subset(
        self,
        query_emb: np.ndarray,
        indices: Optional[np.ndarray] = None,
        n_probe: Optional[int] = None,
    ) -> np.ndarray:
        """Compute cosine similarities (and approximate zero floor outside probed clusters for IVF)."""
        q = np.asarray(query_emb, dtype=np.float32)
        is_full = indices is None or len(indices) == self.n_docs

        if self.backend == "exact_numpy" or self.n_docs < 64:
            target_embs = self.embeddings if is_full else self.embeddings[indices]
            return (target_embs @ q).astype(np.float32)

        if self.backend == "faiss_ivf" and self._faiss_index is not None and is_full:
            probe_k = int(n_probe or self.n_probe)
            self._faiss_index.nprobe = probe_k
            top_search = min(self.n_docs, max(200, probe_k * max(16, self.n_docs // max(1, self.n_clusters))))
            scores, ids = self._faiss_index.search(q.reshape(1, -1), top_search)
            out = np.full(self.n_docs, -1.0, dtype=np.float32)
            valid = ids[0] >= 0
            out[ids[0][valid]] = scores[0][valid]
            return out

        if self.centroids is None:
            target_embs = self.embeddings if is_full else self.embeddings[indices]
            return (target_embs @ q).astype(np.float32)

        probe_k = min(self.n_clusters, int(n_probe or self.n_probe))
        cent_sims = self.centroids @ q
        top_clusters = np.argpartition(cent_sims, -probe_k)[-probe_k:] if probe_k < self.n_clusters else np.arange(self.n_clusters)
        cand_chunks = [self.cluster_doc_ids[int(cid)] for cid in top_clusters if len(self.cluster_doc_ids[int(cid)]) > 0]
        if not cand_chunks:
            return np.full(self.n_docs if is_full else len(indices), -1.0, dtype=np.float32)
        cand_ids = np.concatenate(cand_chunks)

        if is_full:
            out = np.full(self.n_docs, -1.0, dtype=np.float32)
            out[cand_ids] = (self.embeddings[cand_ids] @ q).astype(np.float32)
            return out

        # Map probed global doc IDs to filtered local positions
        pos_map = np.full(self.n_docs, -1, dtype=np.int32)
        pos_map[indices] = np.arange(len(indices), dtype=np.int32)
        local_pos = pos_map[cand_ids]
        keep = local_pos >= 0
        out = np.full(len(indices), -1.0, dtype=np.float32)
        if np.any(keep):
            kept_global = cand_ids[keep]
            kept_local = local_pos[keep]
            out[kept_local] = (self.embeddings[kept_global] @ q).astype(np.float32)
        return out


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
        vector_index_backend: str = "auto",
        ivf_n_probe: Optional[int] = None,
        compute_pca: bool = True,
        precomputed_embeddings: Optional[np.ndarray] = None,
        preloaded_model=None,
    ):
        source_files = resolve_patent_source_files(csv_path)
        if not source_files:
            raise FileNotFoundError(f"Patent dataset not found at: {csv_path}")

        self.csv_path = str(csv_path)
        self._source_files = source_files
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.enable_cross_encoder = enable_cross_encoder
        self.index_sections = index_sections

        self.patents = load_patent_csv(csv_path)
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

        # Preserve authoritative family_id only when verified; compute _dedup_family_key for conservative grouping
        fam_cols = [
            c for c in (
                "docdb_family_id", "inpadoc_family_id", "simple_family_id", "patent_family_id",
                "family_id", "family_id_source", "priority_number", "earliest_priority_number",
                "base_patent_id", "patent_id",
            )
            if c in self.patents.columns
        ]
        fam_rows = self.patents[fam_cols].to_dict(orient="records")
        fam_pairs = [derive_patent_family_with_source(row) for row in fam_rows]
        authoritative_tags = {"docdb_family_id", "inpadoc_family_id", "simple_family_id", "patent_family_id", "explicit_family_id", "base_patent_id"}
        self.patents["_dedup_family_key"] = [fp[0] for fp in fam_pairs]
        self.patents["family_id_source"] = [fp[1] for fp in fam_pairs]
        self.patents["family_id_verified"] = [
            str(fp[1] in authoritative_tags) for fp in fam_pairs
        ]
        self.patents["family_id"] = [
            row_fam if (row_fam or fp[1] in authoritative_tags) else ""
            for row_fam, fp in zip(self.patents["family_id"].tolist(), fam_pairs)
        ]
        self.patents["_cpc_norm"] = self.patents["cpc_class"].map(normalize_cpc_code)
        self._build_citation_graph()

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
        self._bm25_filter_cache: Dict[Tuple, Tuple[np.ndarray, BM25Okapi]] = {}

        self.section_tokenized: Dict[str, List[List[str]]] = {}
        self.section_bm25: Dict[str, Optional[BM25Okapi]] = {}
        self.active_sections: Dict[str, bool] = {}

        if self.index_sections:
            for sec in PATENT_SECTIONS:
                non_empty = bool((self.patents[sec] != "").any())
                self.active_sections[sec] = non_empty
                toks = [patent_tokenize(doc) for doc in self.patents[sec]]
                self.section_tokenized[sec] = toks
                # Avoid BM25 zero-division on completely empty section columns
                has_tokens = any(len(t) > 0 for t in toks)
                self.section_bm25[sec] = BM25Okapi(toks) if has_tokens else None
        else:
            for sec in PATENT_SECTIONS:
                self.active_sections[sec] = bool((self.patents[sec] != "").any())
                self.section_tokenized[sec] = []
                self.section_bm25[sec] = None

        # 2. Dense Semantic Model Initialization & Caching
        if preloaded_model is not None:
            self.model = preloaded_model
        else:
            try:
                self.model = SentenceTransformer(model_name)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load SentenceTransformer model '{model_name}'. "
                    f"If running offline, verify the model is cached locally or stored at a local path. Error: {exc}"
                ) from exc

        self._query_emb_cache: Dict[str, np.ndarray] = {}
        if precomputed_embeddings is not None:
            arr_pre = np.asarray(precomputed_embeddings, dtype=np.float32)
            if len(arr_pre) != len(self.patents):
                raise ValueError(
                    f"precomputed_embeddings row count ({len(arr_pre)}) does not match dataset rows ({len(self.patents)})."
                )
            self.embeddings = arr_pre
        else:
            self.embeddings = self._get_or_compute_embeddings("whole", self.patents["text"].tolist())

        self.vector_index = ScalableVectorIndex(
            self.embeddings,
            backend=vector_index_backend,
            n_probe=ivf_n_probe,
        )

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
        self._ce_pair_cache: Dict[Tuple[str, str, int], float] = {}
        if enable_cross_encoder:
            try:
                self._cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            except Exception as e:
                print(f"Notice: CrossEncoder lazy load deferred: {e}")

        # 4. Compute 2D Semantic Coordinates for Landscape Map
        if compute_pca:
            self._compute_landscape_coordinates()
        else:
            self.pca = None
            self.patents["pca_x"] = 0.0
            self.patents["pca_y"] = 0.0

    def get_corpus_provenance_summary(self) -> Dict:
        """Summarize provenance, uniqueness (records/publications/applications vs verified families), and metadata completeness."""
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

        def _non_empty_nunique(col: str) -> int:
            if col not in self.patents.columns:
                return 0
            vals = self.patents[col].astype(str).str.strip()
            vals = vals[(vals != "") & (~vals.str.lower().isin(["nan", "none", "n/a"]))]
            return int(vals.nunique())

        def _pop_pct(col: str) -> float:
            if col not in self.patents.columns or total == 0:
                return 0.0
            vals = self.patents[col].astype(str).str.strip()
            valid = (vals != "") & (~vals.str.lower().isin(["nan", "none", "n/a"]))
            return round(float(valid.mean() * 100.0), 2)

        verified_fam_mask = (
            self.patents["family_id_verified"].astype(str).str.lower().isin(["true", "1", "yes"])
            & (self.patents["family_id"].astype(str).str.strip() != "")
        )
        unique_verified_families = int(self.patents.loc[verified_fam_mask, "family_id"].astype(str).str.strip().nunique())
        verified_family_records = int(verified_fam_mask.sum())
        verified_cit_mask = self.patents["citations_verified"].astype(str).str.lower().isin(["true", "1", "yes"])
        unique_records = _non_empty_nunique("patent_id") or total
        unique_publications = _non_empty_nunique("publication_number")
        unique_applications = _non_empty_nunique("application_number")
        derived_dedup_keys = int(self.patents["_dedup_family_key"].nunique())

        return {
            "total_records": total,
            "unique_records": unique_records,
            "unique_publications": unique_publications,
            "unique_applications": unique_applications,
            "unique_verified_families": unique_verified_families,
            "unique_families": unique_verified_families,
            "derived_dedup_keys": derived_dedup_keys,
            "verified_family_records": verified_family_records,
            "verified_citation_records": int(verified_cit_mask.sum()),
            "patents_with_citations": int(
                ((self.patents["citation_backward_count"] > 0) | (self.patents["citation_forward_count"] > 0)).sum()
            ),
            "synthetic_records": synthetic_count,
            "real_records": total - synthetic_count,
            "mixed_synthetic_and_real": bool(synthetic_count > 0 and (total - synthetic_count) > 0),
            "verified_metadata_records": verified_count,
            "vector_index_backend": self.vector_index.backend,
            "vector_index_clusters": self.vector_index.n_clusters,
            "vector_index_n_probe": self.vector_index.n_probe,
            "vector_index_memory_mb": self.vector_index.index_memory_mb,
            "ipc_populated_pct": _pop_pct("ipc_section"),
            "cpc_populated_pct": _pop_pct("cpc_class"),
            "claims_populated_pct": _pop_pct("claims"),
            "description_populated_pct": _pop_pct("description"),
            "publication_number_populated_pct": _pop_pct("publication_number"),
            "application_number_populated_pct": _pop_pct("application_number"),
            "assignee_populated_pct": _pop_pct("assignee"),
            "priority_date_populated_pct": _pop_pct("priority_date"),
            "family_id_populated_pct": _pop_pct("family_id"),
            "provenance_sources": provenance_values,
        }

    def _get_cache_key(self, tag: str) -> str:
        """Create unique cache identifier based on file modification, section tag, and model name."""
        src_files = self._source_files if getattr(self, "_source_files", None) else [self.csv_path]
        mtime = "_".join(str(os.path.getmtime(fp)) for fp in src_files if os.path.exists(fp))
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

    def _build_citation_graph(self) -> None:
        """Build bidirectional backward/forward citation maps from cited_patents & cited_by_patents."""
        self._backward_citations: Dict[str, List[str]] = {}
        self._forward_citations: Dict[str, List[str]] = {}
        bwd_sets: Dict[str, set] = {}
        fwd_sets: Dict[str, set] = {}

        def _split_ids(val: str) -> List[str]:
            return [tok.strip() for tok in re.split(r"[,;]+", str(val or "")) if tok.strip()]

        for pid_raw, cited_raw, citing_raw in zip(
            self.patents["patent_id"].tolist(),
            self.patents["cited_patents"].tolist(),
            self.patents["cited_by_patents"].tolist(),
        ):
            pid = str(pid_raw or "").strip()
            if not pid:
                continue
            if cited_raw:
                bwd_sets.setdefault(pid, set())
                for cited in _split_ids(cited_raw):
                    if cited != pid:
                        bwd_sets[pid].add(cited)
                        fwd_sets.setdefault(cited, set()).add(pid)
            if citing_raw:
                fwd_sets.setdefault(pid, set())
                for citing in _split_ids(citing_raw):
                    if citing != pid:
                        fwd_sets[pid].add(citing)
                        bwd_sets.setdefault(citing, set()).add(pid)

        for pid in bwd_sets:
            self._backward_citations[pid] = sorted(bwd_sets[pid])
        for pid in fwd_sets:
            self._forward_citations[pid] = sorted(fwd_sets[pid])

        self.patents["citation_backward_count"] = [
            len(self._backward_citations.get(pid, [])) for pid in self.patents["patent_id"]
        ]
        self.patents["citation_forward_count"] = [
            len(self._forward_citations.get(pid, [])) for pid in self.patents["patent_id"]
        ]

    def get_citation_network(self, patent_ids: List[str]) -> Dict:
        """Analyze backward, forward, and shared co-citation links across retrieved patents."""
        clean_ids = [str(pid).strip() for pid in patent_ids if str(pid).strip()]
        per_patent = {}
        bwd_lookup = {}
        for pid in clean_ids:
            bwd = self._backward_citations.get(pid, [])
            fwd = self._forward_citations.get(pid, [])
            bwd_lookup[pid] = set(bwd)
            per_patent[pid] = {
                "backward_citations": bwd,
                "forward_citations": fwd,
                "backward_count": len(bwd),
                "forward_count": len(fwd),
            }

        co_citations = []
        for i in range(len(clean_ids)):
            for j in range(i + 1, len(clean_ids)):
                p_a, p_b = clean_ids[i], clean_ids[j]
                shared = sorted(bwd_lookup[p_a].intersection(bwd_lookup[p_b]))
                if shared:
                    co_citations.append({"patent_a": p_a, "patent_b": p_b, "shared_cited_patents": shared})

        direct_links = []
        id_set = set(clean_ids)
        for pid in clean_ids:
            for cited in self._backward_citations.get(pid, []):
                if cited in id_set:
                    direct_links.append({"citing": pid, "cited": cited})

        return {
            "per_patent": per_patent,
            "direct_links": direct_links,
            "co_citations": co_citations,
        }

    def _resolve_row_date(self, row: Dict, date_basis: str) -> Optional[str]:
        """Select the applicable prior-art date according to the requested legal/temporal basis."""
        p_dt = parse_iso_date_str(row.get("priority_date"))
        f_dt = parse_iso_date_str(row.get("filing_date"))
        pub_dt = parse_iso_date_str(row.get("publication_date"))

        if date_basis == "publication":
            return pub_dt
        if date_basis == "priority_only":
            return p_dt
        if date_basis == "earliest_verified":
            candidates = [d for d in (p_dt, f_dt, pub_dt) if d is not None]
            return min(candidates) if candidates else None
        # Default 'priority_or_filing': earliest of priority_date and filing_date
        candidates = [d for d in (p_dt, f_dt) if d is not None]
        return min(candidates) if candidates else None

    @staticmethod
    def _evaluate_legal_eligibility(row: Dict, target_priority_date: str) -> str:
        """Assess per-record prior-art temporal eligibility without conflating filing_date with priority_date."""
        pub_dt = parse_iso_date_str(row.get("publication_date"))
        prio_dt = parse_iso_date_str(row.get("priority_date"))
        filing_dt = parse_iso_date_str(row.get("filing_date"))
        if pub_dt and pub_dt < target_priority_date:
            return "Eligible (Published Before Priority: §102(a)(1)/Art.54(2))"
        if prio_dt and prio_dt < target_priority_date:
            return "Conditional (Earlier Priority, Later Pub: §102(a)(2)/Art.54(3))"
        if prio_dt is None and filing_dt and filing_dt < target_priority_date:
            return "Conditional (Earlier Filing Only — Priority Date Unavailable)"
        if pub_dt is None and prio_dt is None and filing_dt is None:
            return "Unverified Date (Requires Manual Check)"
        return "Post-Priority (Not Prior Art)"

    def _get_filtered_indices(
        self,
        ipc_filter: Optional[str] = None,
        cpc_filter: Optional[str] = None,
        cpc_match_mode: str = "hierarchical",
        cutoff_date: Optional[str] = None,
        date_basis: str = "priority_or_filing",
        include_undated: bool = False,
        retrieval_date_from: Optional[str] = None,
        retrieval_date_to: Optional[str] = None,
        target_priority_date: Optional[str] = None,
        eligibility_mode: str = "retrieval_window_only",
        return_stats: bool = False,
    ):
        """Return matching row indices for CPC/IPC, retrieval date window, and legal prior-art eligibility."""
        if cpc_match_mode not in ("hierarchical", "exact"):
            raise ValueError(f"Invalid cpc_match_mode '{cpc_match_mode}'. Use 'hierarchical' or 'exact'.")
        if eligibility_mode not in ("retrieval_window_only", "published_before_priority", "earlier_filing_or_published"):
            raise ValueError(
                f"Invalid eligibility_mode '{eligibility_mode}'. "
                "Use 'retrieval_window_only', 'published_before_priority', or 'earlier_filing_or_published'."
            )

        mask = pd.Series(True, index=self.patents.index)

        ipc_clean = str(ipc_filter or "").strip()
        if ipc_clean and ipc_clean.lower() not in ("all", "all domains"):
            ipc_col = self.patents["ipc_section"].astype(str)
            if len(ipc_clean) == 1 and ipc_clean.isalpha():
                letter = ipc_clean.upper()
                ipc_match = ipc_col.str.upper().str.startswith(letter) | self.patents["_cpc_norm"].map(
                    lambda c: matches_cpc_hierarchy(c, letter, match_mode="hierarchical")
                )
            else:
                ipc_match = ipc_col.str.contains(ipc_clean, case=False, regex=False, na=False)
                prefix_m = re.match(r"^([A-HY])\s*-", ipc_clean.upper())
                if prefix_m:
                    sec_letter = prefix_m.group(1)
                    ipc_match = ipc_match | self.patents["_cpc_norm"].map(
                        lambda c: matches_cpc_hierarchy(c, sec_letter, match_mode="hierarchical")
                    )
            mask = mask & ipc_match

        cpc_clean = str(cpc_filter or "").strip()
        if cpc_clean and cpc_clean.lower() not in ("all", "all cpcs", "all classes"):
            tokens = [normalize_cpc_code(tok) for tok in re.split(r"[,;]+", cpc_clean) if normalize_cpc_code(tok)]
            if tokens:
                cpc_match = self.patents["_cpc_norm"].map(
                    lambda doc_c: any(matches_cpc_hierarchy(doc_c, tok, match_mode=cpc_match_mode) for tok in tokens)
                )
                mask = mask & cpc_match

        norm_cutoff = parse_iso_date_str(cutoff_date)
        if cutoff_date and norm_cutoff is None:
            raise ValueError(f"Invalid cutoff_date '{cutoff_date}'. Expected ISO format YYYY-MM-DD.")
        norm_from = parse_iso_date_str(retrieval_date_from)
        if retrieval_date_from and norm_from is None:
            raise ValueError(f"Invalid retrieval_date_from '{retrieval_date_from}'. Expected ISO format YYYY-MM-DD.")
        norm_to = parse_iso_date_str(retrieval_date_to) or norm_cutoff
        if retrieval_date_to and parse_iso_date_str(retrieval_date_to) is None:
            raise ValueError(f"Invalid retrieval_date_to '{retrieval_date_to}'. Expected ISO format YYYY-MM-DD.")
        norm_priority = parse_iso_date_str(target_priority_date)
        if target_priority_date and norm_priority is None:
            raise ValueError(f"Invalid target_priority_date '{target_priority_date}'. Expected ISO format YYYY-MM-DD.")

        temporal_stats = {
            "cutoff_date": norm_cutoff,
            "retrieval_date_from": norm_from,
            "retrieval_date_to": norm_to,
            "target_priority_date": norm_priority,
            "eligibility_mode": eligibility_mode,
            "date_basis": date_basis,
            "include_undated": include_undated,
            "excluded_post_cutoff": 0,
            "excluded_out_of_window": 0,
            "excluded_legal_ineligible": 0,
            "undated_excluded": 0,
        }

        has_temporal_rule = any(x is not None for x in (norm_from, norm_to, norm_priority))
        if has_temporal_rule:
            records = self.patents[["priority_date", "filing_date", "publication_date"]].to_dict(orient="records")
            date_ok = []
            excluded_window = 0
            excluded_legal = 0
            excluded_undated = 0

            for idx_r, row_r in enumerate(records):
                if not mask.iloc[idx_r]:
                    date_ok.append(False)
                    continue

                # 1. Retrieval Date Window Filter (non-legal portfolio scoping)
                if norm_from is not None or norm_to is not None:
                    eff_dt = self._resolve_row_date(row_r, date_basis)
                    if eff_dt is None:
                        if not include_undated:
                            date_ok.append(False)
                            excluded_undated += 1
                            continue
                    else:
                        if (norm_from is not None and eff_dt < norm_from) or (norm_to is not None and eff_dt > norm_to):
                            date_ok.append(False)
                            excluded_window += 1
                            continue

                # 2. Legal Prior-Art Eligibility Filter (distinct from retrieval window)
                if norm_priority is not None and eligibility_mode != "retrieval_window_only":
                    pub_dt = parse_iso_date_str(row_r.get("publication_date"))
                    pri_dt = parse_iso_date_str(row_r.get("priority_date")) or parse_iso_date_str(row_r.get("filing_date"))
                    if eligibility_mode == "published_before_priority":
                        if pub_dt is None:
                            if not include_undated:
                                date_ok.append(False)
                                excluded_undated += 1
                                continue
                        elif not (pub_dt < norm_priority):
                            date_ok.append(False)
                            excluded_legal += 1
                            continue
                    elif eligibility_mode == "earlier_filing_or_published":
                        if pub_dt is None and pri_dt is None:
                            if not include_undated:
                                date_ok.append(False)
                                excluded_undated += 1
                                continue
                        else:
                            pub_ok = pub_dt is not None and pub_dt < norm_priority
                            pri_ok = pri_dt is not None and pri_dt < norm_priority
                            if not (pub_ok or pri_ok):
                                date_ok.append(False)
                                excluded_legal += 1
                                continue

                date_ok.append(True)

            mask = pd.Series(date_ok, index=self.patents.index)
            temporal_stats["excluded_out_of_window"] = excluded_window
            temporal_stats["excluded_legal_ineligible"] = excluded_legal
            temporal_stats["excluded_post_cutoff"] = excluded_window + excluded_legal
            temporal_stats["undated_excluded"] = excluded_undated

        indices = np.where(mask.to_numpy())[0]
        if return_stats:
            return indices, temporal_stats
        return indices

    def _score_bm25(
        self,
        query_tokens: List[str],
        scope_key: str,
        indices: np.ndarray,
        ipc_filter: Optional[str],
        cpc_filter: Optional[str] = None,
        cutoff_date: Optional[str] = None,
        date_basis: str = "priority_or_filing",
        include_undated: bool = False,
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
            cache_key = (
                scope_key,
                str(ipc_filter or ""),
                str(cpc_filter or ""),
                str(cutoff_date or ""),
                str(date_basis),
                bool(include_undated),
                tuple(int(i) for i in indices[:8]),
                int(len(indices)),
            )
            if cache_key not in self._bm25_filter_cache:
                sub_toks = [base_tokens[i] for i in indices]
                if not any(len(t) > 0 for t in sub_toks):
                    return np.zeros(n_docs, dtype=np.float32)
                self._bm25_filter_cache[cache_key] = (indices, BM25Okapi(sub_toks))
            _, bm25_sub = self._bm25_filter_cache[cache_key]
            raw = np.array(bm25_sub.get_scores(query_tokens), dtype=np.float32)

        return minmax_scale(raw)

    def _build_cross_encoder_pair(
        self,
        query_str: str,
        doc_text: str,
        max_length_override: Optional[int] = None,
    ) -> List[str]:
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
        if max_length_override is not None and int(max_length_override) > 0:
            max_len = min(max_len, int(max_length_override))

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
    def _select_rerank_candidates(
        ranked_all: pd.DataFrame,
        top_k: int,
        top_candidates_for_rerank: int,
        rerank_strategy: str = "adaptive_margin",
        rerank_min_candidates: int = 6,
        rerank_score_margin: float = 0.35,
    ) -> int:
        """Determine candidate shortlist size M via fixed cap or Stage-1 score-margin pruning."""
        max_cap = min(len(ranked_all), max(1, int(top_candidates_for_rerank)))
        if rerank_strategy == "fixed_top_k" or max_cap <= 1:
            return max_cap

        min_cap = min(max_cap, max(int(top_k), int(rerank_min_candidates), 2))
        scores = ranked_all["hybrid_score"].values[:max_cap]
        if len(scores) == 0:
            return max_cap
        top_score = float(scores[0])
        within_margin = int(np.sum(scores >= (top_score - float(rerank_score_margin))))
        return int(min(max_cap, max(min_cap, within_margin)))

    def _score_cross_encoder_batched(
        self,
        query_str: str,
        candidates_df: pd.DataFrame,
        batch_size: int = 32,
        max_length_override: Optional[int] = 256,
        use_cache: bool = True,
        sort_by_length: bool = True,
    ) -> Tuple[np.ndarray, int]:
        """Score candidate pairs using length-sorted batched Cross-Encoder inference and pair caching."""
        n_cand = len(candidates_df)
        logits_out = np.zeros(n_cand, dtype=np.float32)
        if n_cand == 0 or self._cross_encoder is None:
            return logits_out, 0

        q_hash = hashlib.md5(query_str.encode("utf-8")).hexdigest()
        eff_len = int(max_length_override or 512)
        pids = candidates_df["patent_id"].astype(str).tolist()
        texts = candidates_df["text"].astype(str).tolist()

        uncached_indices: List[int] = []
        uncached_pairs: List[List[str]] = []
        cache_hits = 0

        for idx, (pid, doc_text) in enumerate(zip(pids, texts)):
            key = (q_hash, pid, eff_len)
            if use_cache and key in self._ce_pair_cache:
                logits_out[idx] = self._ce_pair_cache[key]
                cache_hits += 1
            else:
                uncached_indices.append(idx)
                uncached_pairs.append(
                    self._build_cross_encoder_pair(query_str, doc_text, max_length_override=max_length_override)
                )

        if uncached_pairs:
            if sort_by_length and len(uncached_pairs) > 1:
                order = sorted(range(len(uncached_pairs)), key=lambda i: len(uncached_pairs[i][1]))
                ordered_pairs = [uncached_pairs[i] for i in order]
            else:
                order = list(range(len(uncached_pairs)))
                ordered_pairs = uncached_pairs

            try:
                import torch

                with torch.inference_mode():
                    raw_scores = self._cross_encoder.predict(
                        ordered_pairs,
                        batch_size=max(1, int(batch_size)),
                        show_progress_bar=False,
                    )
            except ImportError:
                raw_scores = self._cross_encoder.predict(
                    ordered_pairs,
                    batch_size=max(1, int(batch_size)),
                    show_progress_bar=False,
                )

            for pos, orig_sub_idx in enumerate(order):
                orig_idx = uncached_indices[orig_sub_idx]
                score_val = float(raw_scores[pos])
                logits_out[orig_idx] = score_val
                if use_cache:
                    self._ce_pair_cache[(q_hash, pids[orig_idx], eff_len)] = score_val

        return logits_out, cache_hits

    @staticmethod
    def _deduplicate_by_family(ranked_df: pd.DataFrame, max_per_family: int = 1) -> Tuple[pd.DataFrame, Dict]:
        """Cap results per patent family while recording collapsed sibling publications."""
        cap = max(1, int(max_per_family))
        if ranked_df.empty or ("_dedup_family_key" not in ranked_df.columns and "family_id" not in ranked_df.columns):
            return ranked_df, {"families_collapsed": 0, "unique_families_returned": len(ranked_df)}

        seen_counts: Dict[str, int] = {}
        first_row_idx: Dict[str, int] = {}
        kept_rows: List[Dict] = []
        collapsed_lists: Dict[str, List[str]] = {}

        for row in ranked_df.to_dict(orient="records"):
            fam = str(row.get("_dedup_family_key") or row.get("family_id") or row.get("patent_id") or "").strip()
            pid = str(row.get("patent_id") or "").strip()
            cnt = seen_counts.get(fam, 0)
            if cnt < cap:
                seen_counts[fam] = cnt + 1
                if fam not in first_row_idx:
                    first_row_idx[fam] = len(kept_rows)
                    collapsed_lists[fam] = []
                row["family_size"] = seen_counts[fam]
                row["collapsed_family_members"] = ""
                kept_rows.append(row)
            else:
                collapsed_lists[fam].append(pid)
                rep_idx = first_row_idx[fam]
                kept_rows[rep_idx]["family_size"] = seen_counts[fam] + len(collapsed_lists[fam])
                kept_rows[rep_idx]["collapsed_family_members"] = ", ".join(collapsed_lists[fam][:5])

        dedup_df = pd.DataFrame(kept_rows)
        collapsed_total = len(ranked_df) - len(dedup_df)
        return dedup_df, {
            "families_collapsed": int(collapsed_total),
            "unique_families_returned": int(len(first_row_idx)),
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
        cutoff_date: Optional[str] = None,
        date_basis: str = "priority_or_filing",
        include_undated: bool = False,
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
            bm25_sec = self._score_bm25(
                sec_tokens, sec, indices, ipc_filter, cpc_filter, cutoff_date, date_basis, include_undated
            )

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
        cpc_match_mode: str = "hierarchical",  # 'hierarchical' or 'exact'
        cpc_boost_codes: Optional[str] = None,
        cpc_boost_weight: float = 0.0,
        cutoff_date: Optional[str] = None,
        date_basis: str = "priority_or_filing",  # 'priority_or_filing', 'publication', 'earliest_verified'
        include_undated: bool = False,
        retrieval_date_from: Optional[str] = None,
        retrieval_date_to: Optional[str] = None,
        target_priority_date: Optional[str] = None,
        eligibility_mode: str = "retrieval_window_only",
        top_candidates_for_rerank: int = 20,
        rerank_strategy: str = "adaptive_margin",  # 'adaptive_margin' or 'fixed_top_k'
        rerank_batch_size: int = 32,
        rerank_max_length: Optional[int] = 256,
        rerank_min_candidates: int = 6,
        rerank_score_margin: float = 0.35,
        use_rerank_cache: bool = True,
        retrieval_scope: str = "whole_document",  # 'whole_document' or 'section_aware'
        section_weights: Optional[Dict[str, float]] = None,
        section_queries: Optional[Dict[str, str]] = None,
        rrf_k: int = 60,
        rrf_lexical_weight: float = 0.5,
        rerank_blend_alpha: float = 0.3,
        include_section_scores: bool = False,
        deduplicate_families: bool = True,
        max_per_family: int = 1,
    ) -> Tuple[pd.DataFrame, Dict]:
        """Execute patent retrieval across lexical, dense semantic, and section-aware modalities."""
        start_t = time.perf_counter()
        query_str = str(query or "").strip()
        if not query_str:
            return pd.DataFrame(), {}

        if not (0.0 <= lexical_weight <= 1.0):
            raise ValueError(f"lexical_weight must be in [0, 1], got {lexical_weight}")
        if not (0.0 <= float(cpc_boost_weight) <= 0.5):
            raise ValueError(f"cpc_boost_weight must be in [0.0, 0.5], got {cpc_boost_weight}")
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        if retrieval_scope not in ("whole_document", "section_aware"):
            raise ValueError(f"Invalid retrieval_scope '{retrieval_scope}'. Use 'whole_document' or 'section_aware'.")
        if date_basis not in ("priority_only", "priority_or_filing", "publication", "earliest_verified"):
            raise ValueError(
                f"Invalid date_basis '{date_basis}'. Use 'priority_only', 'priority_or_filing', 'publication', or 'earliest_verified'."
            )

        indices, temporal_stats = self._get_filtered_indices(
            ipc_filter=ipc_filter,
            cpc_filter=cpc_filter,
            cpc_match_mode=cpc_match_mode,
            cutoff_date=cutoff_date,
            date_basis=date_basis,
            include_undated=include_undated,
            retrieval_date_from=retrieval_date_from,
            retrieval_date_to=retrieval_date_to,
            target_priority_date=target_priority_date,
            eligibility_mode=eligibility_mode,
            return_stats=True,
        )
        query_tokens = patent_tokenize(query_str)
        query_emb = self.encode_query(query_str)
        effective_weights = validate_section_weights(section_weights)

        # Strict empty-result handling when IPC/CPC or temporal filter matches zero patents
        if len(indices) == 0:
            empty_df = self.patents.iloc[0:0].copy()
            for col in ("lexical_score", "semantic_score", "hybrid_score", "rerank_score", "classification_boost"):
                empty_df[col] = pd.Series(dtype=float)
            empty_df["temporal_eligibility"] = pd.Series(dtype=str)
            novelty_analysis = self._analyze_prior_art_collision(query_tokens, empty_df)
            novelty_analysis.update({
                "elapsed_ms": round((time.perf_counter() - start_t) * 1000.0, 2),
                "retrieval_scope": retrieval_scope,
                "section_weights": effective_weights,
                "filtered_count": 0,
                "filter_matched": False,
                "ipc_filter": ipc_filter,
                "cpc_filter": cpc_filter,
                "cpc_match_mode": cpc_match_mode,
                "classification_boost_applied": False,
                "temporal_stats": temporal_stats,
                "citation_network": {"per_patent": {}, "direct_links": [], "co_citations": []},
                "families_collapsed": 0,
                "deduplicate_families": deduplicate_families,
                "max_per_family": max_per_family,
                "query_coords": [0.0, 0.0],
            })
            return empty_df, novelty_analysis

        filtered_patents = self.patents.iloc[indices].copy().reset_index(drop=True)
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
                cutoff_date=cutoff_date,
                date_basis=date_basis,
                include_undated=include_undated,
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
            if mode == "semantic_only":
                bm25_norm = np.zeros(len(indices), dtype=np.float32)
            else:
                bm25_norm = self._score_bm25(
                    query_tokens, "whole", indices, ipc_filter, cpc_filter, cutoff_date, date_basis, include_undated
                )
            if mode == "lexical_only":
                sem_norm = np.zeros(len(indices), dtype=np.float32)
            else:
                idx_arg = None if len(indices) == len(self.patents) else indices
                cos_sim = self.vector_index.score_subset(query_emb, idx_arg)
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
                    cutoff_date=cutoff_date,
                    date_basis=date_basis,
                    include_undated=include_undated,
                    section_weights=section_weights,
                    section_queries=section_queries,
                    lexical_weight=lexical_weight,
                    mode=mode,
                    rrf_k=rrf_k,
                    rrf_lexical_weight=rrf_lexical_weight,
                )

        # Optional hierarchical CPC/IPC ranking boost
        boost_tokens = [tok.strip() for tok in re.split(r"[,;]+", str(cpc_boost_codes or "")) if tok.strip()]
        boost_applied = bool(boost_tokens and float(cpc_boost_weight) > 0.0)
        if boost_applied:
            boost_vec = np.array(
                [
                    float(cpc_boost_weight)
                    * compute_classification_boost_factor(r["cpc_class"], r["ipc_section"], boost_tokens)
                    for r in filtered_patents[["cpc_class", "ipc_section"]].to_dict(orient="records")
                ],
                dtype=np.float32,
            )
            final_scores = np.clip(final_scores + boost_vec, 0.0, 1.0 + float(cpc_boost_weight))
        else:
            boost_vec = np.zeros(len(filtered_patents), dtype=np.float32)

        filtered_patents["lexical_score"] = np.round(bm25_norm, 4)
        filtered_patents["semantic_score"] = np.round(sem_norm, 4)
        filtered_patents["classification_boost"] = np.round(boost_vec, 4)
        filtered_patents["hybrid_score"] = np.round(final_scores, 4)
        filtered_patents["rerank_score"] = filtered_patents["hybrid_score"]

        # Annotate per-result temporal eligibility clearly
        norm_prio = temporal_stats.get("target_priority_date")
        if norm_prio:
            filtered_patents["temporal_eligibility"] = [
                self._evaluate_legal_eligibility(r, norm_prio)
                for r in filtered_patents[["priority_date", "filing_date", "publication_date"]].to_dict(orient="records")
            ]
        elif temporal_stats.get("retrieval_date_from") or temporal_stats.get("retrieval_date_to"):
            filtered_patents["temporal_eligibility"] = "Retrieval Date Window Only (Not Legal Eligibility)"
        else:
            filtered_patents["temporal_eligibility"] = "Unfiltered (No Priority Date Cutoff)"

        if section_scores_dict is not None:
            for sec in PATENT_SECTIONS:
                filtered_patents[f"{sec}_score"] = np.round(section_scores_dict[sec], 4)

        # 4. Optional Two-Stage Cross-Encoder Neural Re-Ranking (batched, length-sorted & candidate-pruned)
        ranked_all = filtered_patents.sort_values("hybrid_score", ascending=False).reset_index(drop=True)
        rerank_stats = {
            "enabled": False,
            "rerank_strategy": rerank_strategy,
            "rerank_batch_size": int(rerank_batch_size),
            "rerank_max_length": int(rerank_max_length or 512),
            "candidates_selected": 0,
            "cache_hits": 0,
            "rerank_ms": 0.0,
        }
        if mode in ("neural_rerank", "rrf_rerank") and self._cross_encoder is not None and len(ranked_all) > 1:
            t_rr = time.perf_counter()
            candidate_k = self._select_rerank_candidates(
                ranked_all=ranked_all,
                top_k=top_k,
                top_candidates_for_rerank=top_candidates_for_rerank,
                rerank_strategy=rerank_strategy,
                rerank_min_candidates=rerank_min_candidates,
                rerank_score_margin=rerank_score_margin,
            )
            candidates = ranked_all.head(candidate_k).copy()
            tail = ranked_all.iloc[candidate_k:].copy()

            try:
                ce_logits, cache_hits = self._score_cross_encoder_batched(
                    query_str=query_str,
                    candidates_df=candidates,
                    batch_size=rerank_batch_size,
                    max_length_override=rerank_max_length,
                    use_cache=use_rerank_cache,
                    sort_by_length=True,
                )
                ce_norm = minmax_scale(np.array(ce_logits, dtype=np.float32))
                candidates["rerank_score"] = np.round(ce_norm, 4)
                blend_a = float(np.clip(rerank_blend_alpha, 0.0, 1.0))
                candidates["hybrid_score"] = np.round(
                    blend_a * candidates["hybrid_score"].values + (1.0 - blend_a) * ce_norm, 4
                )
                candidates = candidates.sort_values("hybrid_score", ascending=False)
                ranked_all = pd.concat([candidates, tail], ignore_index=True)
                rerank_stats.update({
                    "enabled": True,
                    "candidates_selected": int(candidate_k),
                    "cache_hits": int(cache_hits),
                    "rerank_ms": round((time.perf_counter() - t_rr) * 1000.0, 2),
                })
            except Exception as e:
                print(f"Cross-encoder re-ranking fallback: {e}")

        # 5. Post-Reranking Patent Family Deduplication
        family_stats = {"families_collapsed": 0, "unique_families_returned": len(ranked_all)}
        if deduplicate_families:
            ranked_all, family_stats = self._deduplicate_by_family(ranked_all, max_per_family=max_per_family)

        results = ranked_all.head(max(1, int(top_k))).reset_index(drop=True)
        citation_net = self.get_citation_network(results["patent_id"].tolist())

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
        novelty_analysis["cpc_match_mode"] = cpc_match_mode
        novelty_analysis["classification_boost_applied"] = boost_applied
        novelty_analysis["temporal_stats"] = temporal_stats
        novelty_analysis["citation_network"] = citation_net
        novelty_analysis["deduplicate_families"] = deduplicate_families
        novelty_analysis["max_per_family"] = max_per_family
        novelty_analysis["families_collapsed"] = family_stats["families_collapsed"]
        novelty_analysis["rerank_stats"] = rerank_stats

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
            "score_calibration_status": "uncalibrated_heuristic_similarity",
            "overlapping_keywords": overlapping,
            "distinctive_novel_keywords": distinctive_novel,
            "top_match_id": str(top_results["patent_id"].iloc[0]),
            "top_match_title": str(top_results["title"].iloc[0]),
        }

    # Alias for backward compatibility
    _analyze_novelty = _analyze_prior_art_collision
