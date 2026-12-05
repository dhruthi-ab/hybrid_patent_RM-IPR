"""Script to download USPTO patent data with strict metadata provenance.

Supports:
1. PatentsView PatentSearch API v1 (`source="patentsview"`, requires `PATENTSVIEW_API_KEY`)
2. Harvard USPTO Patent Dataset on Hugging Face (`source="hupd"`, verified metadata & claims)
3. Hugging Face `ccdv/patent-classification` (`source="ccdv"`, abstract + IPC section label only)

Guarantees:
- Never fabricates patent IDs, claims, filing dates, assignees, inventors, CPC codes, or Google Patents URLs.
- Records explicit provenance columns (`data_provenance`, `metadata_verified`, `is_synthetic`) and a JSON manifest.
"""

from datetime import datetime, timezone
import html
import json
import os
import re
from typing import Dict, List, Optional

import pandas as pd

IPC_SECTION_MAPPING = {
    0: ("A", "A - Human Necessities (MedTech, Agriculture, Consumer Goods)"),
    1: ("B", "B - Performing Operations & Transporting (Automotive, Aviation, Robotics)"),
    2: ("C", "C - Chemistry & Metallurgy (Materials, Polymers, Nanotech)"),
    3: ("D", "D - Textiles & Paper"),
    4: ("E", "E - Fixed Constructions (Civil Engineering, Infrastructure)"),
    5: ("F", "F - Mechanical Engineering, Lighting, Heating, Engines"),
    6: ("G", "G - Physics & Computing (AI, Software, Sensors, Optics)"),
    7: ("H", "H - Electricity & Electronics (Semiconductors, 5G/6G, Circuits)"),
    8: ("Y", "Y - Emerging Cross-Sectional Technologies (CleanTech, Quantum)"),
}

IPC_LETTER_TITLES = {letter: label for letter, label in IPC_SECTION_MAPPING.values()}


def normalize_patent_text(text: Optional[str]) -> str:
    """Decode HTML entities and collapse spacing artifacts in raw patent text."""
    if text is None:
        return ""
    raw = str(text)
    # Fix spaced HTML entities seen in older corpora, e.g. '&# 39 ;' -> '&#39;'
    raw = re.sub(r"&#\s*(\d+)\s*;", r"&#\1;", raw)
    raw = re.sub(r"&\s*([a-zA-Z]+)\s*;", r"&\1;", raw)
    decoded = html.unescape(raw)
    decoded = re.sub(r"\s+'\s*(s|t|re|ve|ll|d|m)\b", r"'\1", decoded, flags=re.IGNORECASE)
    decoded = re.sub(r"\s+([,.;:!?])", r"\1", decoded)
    decoded = re.sub(r"\s+", " ", decoded).strip()
    return decoded


def clean_extracted_title(text: Optional[str]) -> str:
    """Extract a concise fallback title from the first sentence of an abstract when title is absent."""
    cleaned = normalize_patent_text(text)
    if not cleaned:
        return "Untitled Patent Abstract"
    sentences = re.split(r"[.;\n]", cleaned)
    first = sentences[0].strip() if sentences and sentences[0].strip() else cleaned
    title = re.sub(r"^(a|an|the)\s+", "", first, flags=re.IGNORECASE)
    words = title.split()
    if len(words) > 12:
        title = " ".join(words[:12])
    return title.title() if title else "Untitled Patent Abstract"


def _write_provenance_manifest(out_path: str, df: pd.DataFrame, source_desc: str, source_url: str, verified: bool) -> None:
    """Write a companion provenance JSON file next to the exported CSV."""
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_csv": out_path,
        "record_count": int(len(df)),
        "source": source_desc,
        "source_url": source_url,
        "metadata_verified": bool(verified),
        "is_synthetic": False,
        "field_coverage": {
            col: round(float((df[col].astype(str).str.strip() != "").mean()), 4)
            for col in (
                "patent_id", "publication_number", "application_number", "priority_number",
                "title", "abstract", "description", "claims",
                "cpc_class", "ipc_section", "priority_date", "filing_date", "publication_date",
                "assignee", "inventor", "family_id", "cited_patents", "cited_by_patents",
                "source_url", "source_dataset", "source_record_id",
            )
            if col in df.columns
        },
    }
    manifest_path = f"{out_path}.provenance.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def _format_google_patent_url(pub_or_pat_id: str) -> str:
    """Return a Google Patents URL only for verified USPTO publication/grant identifiers."""
    clean = re.sub(r"[^A-Za-z0-9]", "", str(pub_or_pat_id or "").upper())
    if not clean:
        return ""
    if clean.startswith(("US", "EP", "WO", "CN", "JP", "KR")):
        return f"https://patents.google.com/patent/{clean}/en"
    if clean.isdigit() and len(clean) >= 6:
        return f"https://patents.google.com/patent/US{clean}/en"
    return ""


def _extract_authoritative_family(record: Dict) -> tuple:
    """Return (family_id, family_id_source, family_id_verified) only from genuine family identifiers."""
    for field_name in ("docdb_family_id", "inpadoc_family_id", "simple_family_id", "patent_family_id"):
        val = str(record.get(field_name) or "").strip()
        if val:
            return val, field_name, True
    return "", "unavailable", False


def _extract_verified_priority_date(record: Dict) -> tuple:
    """Return (priority_date, priority_date_status) without ever substituting filing_date."""
    for field_name in ("priority_date", "earliest_priority_date"):
        val = str(record.get(field_name) or "").strip()
        if val:
            return val, "verified"

    foreign_prio = record.get("foreign_priority") or record.get("priority_claims") or []
    if isinstance(foreign_prio, list):
        dates = []
        for entry in foreign_prio:
            if isinstance(entry, dict):
                d = str(entry.get("filing_date") or entry.get("priority_date") or "").strip()
                if d:
                    dates.append(d)
        if dates:
            return min(dates), "verified_foreign_priority"
    return "", "unavailable"


def fetch_patentsview_citations(
    patent_ids: List[str],
    api_key: Optional[str] = None,
    timeout: int = 30,
    max_pages_per_batch: int = 5,
) -> tuple:
    """Fetch verified backward and forward U.S. patent citations via PatentsView v1 us_patent_citation."""
    key = (api_key or os.environ.get("PATENTSVIEW_API_KEY", "")).strip()
    if not key or not patent_ids:
        return {}, {}, False

    import requests

    def _strip_us(pid: str) -> str:
        clean = str(pid or "").strip().upper()
        return clean[2:] if clean.startswith("US") else clean

    def _fmt_us(raw: str) -> str:
        clean = re.sub(r"[^A-Za-z0-9]", "", str(raw or "").strip().upper())
        if not clean:
            return ""
        return clean if clean.startswith(("US", "EP", "WO", "CN", "JP", "KR")) else f"US{clean}"

    url = "https://search.patentsview.org/api/v1/patent/us_patent_citation/"
    headers = {"X-Api-Key": key, "Content-Type": "application/json"}
    backward_map: Dict[str, List[str]] = {}
    forward_map: Dict[str, List[str]] = {}
    any_succeeded = False

    raw_ids = sorted({_strip_us(p) for p in patent_ids if _strip_us(p)})
    for start in range(0, len(raw_ids), 25):
        batch = raw_ids[start:start + 25]

        # 1. Backward citations (patents cited BY our patents)
        after = None
        for _ in range(max_pages_per_batch):
            opts: Dict = {"size": 250}
            if after is not None:
                opts["after"] = after
            payload = {
                "q": {"patent_id": batch},
                "f": ["patent_id", "citation_patent_id", "citation_sequence"],
                "o": opts,
            }
            resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
            if resp.status_code != 200:
                break
            any_succeeded = True
            rows = resp.json().get("us_patent_citations") or []
            if not rows:
                break
            for r in rows:
                src_pid = _fmt_us(r.get("patent_id"))
                tgt_pid = _fmt_us(r.get("citation_patent_id"))
                if src_pid and tgt_pid and src_pid != tgt_pid:
                    backward_map.setdefault(src_pid, [])
                    if tgt_pid not in backward_map[src_pid]:
                        backward_map[src_pid].append(tgt_pid)
            if len(rows) < 250:
                break
            last = rows[-1]
            after = [last.get("patent_id"), last.get("citation_sequence")]

        # 2. Forward citations (patents CITING our patents)
        after_fwd = None
        for _ in range(max_pages_per_batch):
            opts_fwd: Dict = {"size": 250}
            if after_fwd is not None:
                opts_fwd["after"] = after_fwd
            payload_fwd = {
                "q": {"citation_patent_id": batch},
                "f": ["patent_id", "citation_patent_id", "citation_sequence"],
                "o": opts_fwd,
            }
            resp_fwd = requests.post(url, json=payload_fwd, headers=headers, timeout=timeout)
            if resp_fwd.status_code != 200:
                break
            any_succeeded = True
            rows_fwd = resp_fwd.json().get("us_patent_citations") or []
            if not rows_fwd:
                break
            for r in rows_fwd:
                citing_pid = _fmt_us(r.get("patent_id"))
                cited_pid = _fmt_us(r.get("citation_patent_id"))
                if citing_pid and cited_pid and citing_pid != cited_pid:
                    forward_map.setdefault(cited_pid, [])
                    if citing_pid not in forward_map[cited_pid]:
                        forward_map[cited_pid].append(citing_pid)
            if len(rows_fwd) < 250:
                break
            last_f = rows_fwd[-1]
            after_fwd = [last_f.get("patent_id"), last_f.get("citation_sequence")]

    return backward_map, forward_map, any_succeeded


def fetch_from_patentsview(
    n_samples: int = 250,
    api_key: Optional[str] = None,
    query_filter: Optional[Dict] = None,
    fetch_citations: bool = True,
) -> Optional[pd.DataFrame]:
    """Fetch verified granted USPTO patents via PatentsView PatentSearch API v1."""
    key = api_key or os.environ.get("PATENTSVIEW_API_KEY", "").strip()
    if not key:
        return None

    import requests

    url = "https://search.patentsview.org/api/v1/patent/"
    headers = {"X-Api-Key": key, "Content-Type": "application/json"}
    q = query_filter or {"_gte": {"patent_date": "2020-01-01"}}
    base_fields = [
        "patent_id",
        "patent_title",
        "patent_abstract",
        "patent_date",
        "application",
        "cpc_current",
        "assignees",
        "inventors",
    ]
    fields = base_fields + ["g_claims.claim_text", "g_claims.claim_sequence"]
    records: List[Dict] = []
    after_cursor = None
    retrieved_at = datetime.now(timezone.utc).isoformat()

    while len(records) < n_samples:
        batch_size = min(100, n_samples - len(records))
        opts: Dict = {"size": batch_size}
        if after_cursor is not None:
            opts["after"] = after_cursor
        payload = {"q": q, "f": fields, "o": opts}
        resp = requests.post(url, json=payload, headers=headers, timeout=30)
        if resp.status_code == 400 and fields != base_fields:
            # Fallback if endpoint rejects nested claim fields
            fields = base_fields
            payload = {"q": q, "f": fields, "o": opts}
            resp = requests.post(url, json=payload, headers=headers, timeout=30)
        if resp.status_code != 200:
            raise RuntimeError(f"PatentsView API error {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        patents = data.get("patents") or []
        if not patents:
            break

        for item in patents:
            raw_pid = str(item.get("patent_id") or "").strip()
            if not raw_pid:
                continue
            pat_id = raw_pid if raw_pid.upper().startswith("US") else f"US{raw_pid}"
            cpcs = item.get("cpc_current") or []
            cpc_code = ""
            ipc_section = ""
            if isinstance(cpcs, list) and cpcs:
                first_cpc = cpcs[0] if isinstance(cpcs[0], dict) else {}
                cpc_code = str(
                    first_cpc.get("cpc_subgroup_id")
                    or first_cpc.get("cpc_group_id")
                    or first_cpc.get("cpc_subclass_id")
                    or ""
                ).strip()
                sec_letter = str(first_cpc.get("cpc_section_id") or (cpc_code[:1] if cpc_code else "")).upper()
                ipc_section = IPC_LETTER_TITLES.get(sec_letter, sec_letter)

            assignees = item.get("assignees") or []
            assignee_str = "; ".join(
                str(a.get("assignee_organization") or f"{a.get('assignee_individual_name_first', '')} {a.get('assignee_individual_name_last', '')}").strip()
                for a in assignees
                if isinstance(a, dict)
            ).strip("; ")

            inventors = item.get("inventors") or []
            inventor_str = "; ".join(
                f"{inv.get('inventor_name_first', '')} {inv.get('inventor_name_last', '')}".strip()
                for inv in inventors
                if isinstance(inv, dict)
            ).strip("; ")

            apps = item.get("application") or []
            app_id = ""
            pub_date = str(item.get("patent_date") or "").strip()
            filing_date = ""
            if isinstance(apps, list) and apps and isinstance(apps[0], dict):
                app_id = str(apps[0].get("application_id") or "").strip()
                if apps[0].get("filing_date"):
                    filing_date = str(apps[0]["filing_date"]).strip()

            fam_id, fam_src, fam_ver = _extract_authoritative_family(item)
            prio_date, prio_status = _extract_verified_priority_date(item)

            raw_claims = item.get("g_claims") or []
            claims_list: List[str] = []
            if isinstance(raw_claims, list):
                sorted_claims = sorted(
                    [c for c in raw_claims if isinstance(c, dict) and c.get("claim_text")],
                    key=lambda c: int(c.get("claim_sequence") or 0),
                )
                claims_list = [normalize_patent_text(c["claim_text"]) for c in sorted_claims]
            claims_text = " ".join(claims_list).strip()

            records.append({
                "patent_id": pat_id,
                "publication_number": pat_id,
                "application_number": app_id,
                "priority_number": "",
                "title": normalize_patent_text(item.get("patent_title")),
                "abstract": normalize_patent_text(item.get("patent_abstract")),
                "description": "",
                "claims": claims_text,
                "cpc_class": cpc_code,
                "ipc_section": ipc_section,
                "priority_date": prio_date,
                "priority_date_status": prio_status,
                "filing_date": filing_date,
                "publication_date": pub_date,
                "assignee": assignee_str,
                "inventor": inventor_str,
                "family_id": fam_id,
                "family_id_source": fam_src,
                "family_id_verified": fam_ver,
                "cited_patents": "",
                "cited_by_patents": "",
                "citation_source": "unavailable",
                "citations_verified": False,
                "source_url": _format_google_patent_url(pat_id),
                "source_dataset": "uspto:patentsview_v1",
                "source_record_id": raw_pid,
                "retrieved_at_utc": retrieved_at,
                "data_provenance": "uspto:patentsview_v1",
                "metadata_verified": True,
                "is_synthetic": False,
            })

        after_cursor = patents[-1].get("patent_id")
        if not after_cursor or len(patents) < batch_size:
            break

    if not records:
        return None

    if fetch_citations:
        try:
            bwd_map, fwd_map, cit_ok = fetch_patentsview_citations(
                [r["patent_id"] for r in records], api_key=key
            )
            if cit_ok:
                for r in records:
                    pid = r["patent_id"]
                    r["cited_patents"] = "; ".join(bwd_map.get(pid, []))
                    r["cited_by_patents"] = "; ".join(fwd_map.get(pid, []))
                    r["citation_source"] = "uspto:patentsview_v1/us_patent_citation"
                    r["citations_verified"] = True
        except Exception as exc:
            print(f"PatentsView citation fetch skipped/failed: {exc}")

    return pd.DataFrame(records)


def fetch_from_hupd(n_samples: int = 500, split: str = "validation") -> Optional[pd.DataFrame]:
    """Stream verified USPTO patent application records from Harvard USPTO Patent Dataset (HUPD/hupd)."""
    from datasets import load_dataset

    ds = load_dataset("HUPD/hupd", name="sample", split=split, streaming=True)
    records: List[Dict] = []

    for row in ds:
        if len(records) >= n_samples:
            break
        pub_num = str(row.get("patent_number") or row.get("publication_number") or "").strip()
        app_num = str(row.get("application_number") or "").strip()
        pat_id = pub_num or app_num
        if not pat_id:
            continue

        cpc_code = str(row.get("main_cpc_label") or "").strip()
        if not cpc_code and isinstance(row.get("cpc_labels"), list) and row["cpc_labels"]:
            cpc_code = str(row["cpc_labels"][0]).strip()
        ipcr_code = str(row.get("main_ipcr_label") or "").strip()
        sec_letter = (cpc_code[:1] or ipcr_code[:1]).upper()
        ipc_section = IPC_LETTER_TITLES.get(sec_letter, sec_letter)

        inventors = row.get("inventor_list") or []
        inventor_names: List[str] = []
        if isinstance(inventors, list):
            for inv in inventors:
                if isinstance(inv, dict):
                    full = " ".join(
                        str(inv.get(k) or "").strip()
                        for k in ("inventor_name_first", "inventor_name_last")
                        if inv.get(k)
                    ).strip()
                    if full:
                        inventor_names.append(full)
                elif str(inv).strip():
                    inventor_names.append(str(inv).strip())

        desc_parts = [
            normalize_patent_text(row.get("background")),
            normalize_patent_text(row.get("summary")),
            normalize_patent_text(row.get("full_description")),
        ]
        description = " ".join(p for p in desc_parts if p)[:4000]

        filing_date = str(row.get("filing_date") or "").strip()
        pub_date = str(row.get("date_published") or row.get("patent_issue_date") or "").strip()
        fam_id, fam_src, fam_ver = _extract_authoritative_family(row)
        prio_date, prio_status = _extract_verified_priority_date(row)

        raw_cited = row.get("cited_patents") or row.get("backward_citations") or ""
        if isinstance(raw_cited, list):
            raw_cited = "; ".join(str(x).strip() for x in raw_cited if str(x).strip())
        raw_cited = str(raw_cited).strip()
        raw_cited_by = row.get("cited_by_patents") or row.get("forward_citations") or ""
        if isinstance(raw_cited_by, list):
            raw_cited_by = "; ".join(str(x).strip() for x in raw_cited_by if str(x).strip())
        raw_cited_by = str(raw_cited_by).strip()
        has_cit = bool(raw_cited or raw_cited_by)

        records.append({
            "patent_id": pat_id,
            "publication_number": pub_num,
            "application_number": app_num,
            "priority_number": "",
            "title": normalize_patent_text(row.get("title")),
            "abstract": normalize_patent_text(row.get("abstract")),
            "description": description,
            "claims": normalize_patent_text(row.get("claims")),
            "cpc_class": cpc_code,
            "ipc_section": ipc_section,
            "priority_date": prio_date,
            "priority_date_status": prio_status,
            "filing_date": filing_date,
            "publication_date": pub_date,
            "assignee": "",
            "inventor": "; ".join(inventor_names),
            "family_id": fam_id,
            "family_id_source": fam_src,
            "family_id_verified": fam_ver,
            "cited_patents": raw_cited,
            "cited_by_patents": raw_cited_by,
            "citation_source": "hf:HUPD/hupd" if has_cit else "unavailable",
            "citations_verified": has_cit,
            "source_url": _format_google_patent_url(pub_num),
            "source_dataset": "hf:HUPD/hupd",
            "source_record_id": app_num or pub_num,
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "data_provenance": "hf:HUPD/hupd",
            "metadata_verified": True,
            "is_synthetic": False,
        })

    return pd.DataFrame(records) if records else None


def fetch_from_ccdv_abstracts(n_samples: int = 1000) -> Optional[pd.DataFrame]:
    """Fetch real patent abstracts & IPC section labels from ccdv/patent-classification without fabricating metadata."""
    url = "https://huggingface.co/datasets/ccdv/patent-classification/resolve/main/abstract/validation-00000-of-00001.parquet"
    df = pd.read_parquet(url)
    print(f"Downloaded raw ccdv/patent-classification dataset with {len(df)} records.")

    df = df.reset_index(drop=False).rename(columns={"index": "source_row_idx"})
    if n_samples and n_samples < len(df):
        df = df.sample(n=n_samples, random_state=42).reset_index(drop=True)

    records: List[Dict] = []
    for _, row in df.iterrows():
        raw_text = normalize_patent_text(row.get("text"))
        if not raw_text:
            continue
        label = int(row["label"])
        src_idx = int(row["source_row_idx"])
        _, ipc_section = IPC_SECTION_MAPPING.get(label, ("", ""))

        # Preserve honest internal dataset ID; do not invent fake US patent numbers, claims, dates, or assignees.
        record_id = f"CCDV-VAL-{src_idx:05d}"
        records.append({
            "patent_id": record_id,
            "publication_number": "",
            "application_number": "",
            "priority_number": "",
            "title": clean_extracted_title(raw_text),
            "abstract": raw_text[0].upper() + raw_text[1:] if len(raw_text) > 1 else raw_text.upper(),
            "description": "",
            "claims": "",
            "cpc_class": "",
            "ipc_section": ipc_section,
            "priority_date": "",
            "priority_date_status": "unavailable",
            "filing_date": "",
            "publication_date": "",
            "assignee": "",
            "inventor": "",
            "family_id": "",
            "family_id_source": "unavailable",
            "family_id_verified": False,
            "cited_patents": "",
            "cited_by_patents": "",
            "citation_source": "unavailable",
            "citations_verified": False,
            "source_url": "https://huggingface.co/datasets/ccdv/patent-classification",
            "source_dataset": "hf:ccdv/patent-classification",
            "source_record_id": str(src_idx),
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "data_provenance": "hf:ccdv/patent-classification (abstract+ipc_label_only; bibliographic_fields_absent)",
            "metadata_verified": False,
            "is_synthetic": False,
        })

    return pd.DataFrame(records) if records else None


_PUB_ID_RE = re.compile(r"^(?:(?:US|EP|WO|CN|JP|KR|DE|GB|FR)[A-Z0-9]{4,}|\d{6,13})$", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")


def verify_publication_identifier(pub_id: Optional[str]) -> bool:
    """Validate patent publication/grant identifier syntax (empty is treated as absent, not valid)."""
    clean = re.sub(r"[\s,\-]+", "", str(pub_id or "").strip().upper())
    if not clean or clean.startswith("SYN") or clean.startswith("CCDV"):
        return False
    return bool(_PUB_ID_RE.match(clean))


def verify_source_url(url: Optional[str], pub_or_patent_id: Optional[str] = None) -> Dict[str, bool]:
    """Verify source URL format and optional alignment with a Google Patents publication identifier."""
    raw = str(url or "").strip()
    if not raw:
        return {"present": False, "valid_format": False, "matches_identifier": False}
    valid_fmt = raw.startswith(("https://", "http://")) and "." in raw[8:]
    matches_id = True
    if valid_fmt and "patents.google.com/patent/" in raw.lower() and pub_or_patent_id:
        clean_id = re.sub(r"[^A-Za-z0-9]", "", str(pub_or_patent_id).upper())
        if clean_id:
            matches_id = clean_id in raw.upper()
    return {"present": True, "valid_format": valid_fmt, "matches_identifier": bool(valid_fmt and matches_id)}


def _load_df_for_audit(csv_path_or_df) -> pd.DataFrame:
    """Load a CSV (or sharded CSV parts / .gz) or clone a DataFrame for quality auditing."""
    if isinstance(csv_path_or_df, pd.DataFrame):
        return csv_path_or_df.fillna("")
    target_p = str(csv_path_or_df)
    if os.path.exists(target_p):
        return pd.read_csv(target_p, dtype=str, keep_default_na=False)
    stem, ext = os.path.splitext(target_p)
    ext = ext or ".csv"
    parent = os.path.dirname(target_p) or "."
    base_name = os.path.basename(stem)
    pat = re.compile(rf"^{re.escape(base_name)}_part(\d+){re.escape(ext)}$", re.IGNORECASE)
    shards = []
    if os.path.isdir(parent):
        for fn in os.listdir(parent):
            m = pat.match(fn)
            if m:
                shards.append((int(m.group(1)), os.path.join(parent, fn)))
    shards.sort(key=lambda it: it[0])
    if shards:
        return pd.concat(
            [pd.read_csv(fp, dtype=str, keep_default_na=False) for _, fp in shards],
            ignore_index=True,
        )
    if not target_p.lower().endswith(".gz") and os.path.exists(target_p + ".gz"):
        return pd.read_csv(target_p + ".gz", dtype=str, keep_default_na=False)
    return pd.read_csv(target_p, dtype=str, keep_default_na=False)


def enforce_real_only_corpus(csv_path_or_df) -> Dict:
    """Verify a corpus contains zero synthetic records before reporting real-world retrieval metrics."""
    audit = validate_patent_dataset(csv_path_or_df)
    if audit.get("synthetic_records", 0) > 0 or audit.get("mixed_synthetic_and_real", False):
        raise ValueError(
            f"Corpus failed real-only provenance check: synthetic_records={audit.get('synthetic_records', 0)}, "
            f"mixed_synthetic_and_real={audit.get('mixed_synthetic_and_real', False)}. "
            "Do not mix synthetic records with real patent records when reporting real-world performance."
        )
    return audit


def validate_patent_dataset(csv_path_or_df) -> Dict:
    """Audit a patent CSV or DataFrame for metadata authenticity, synthetic markers, duplicates, URLs, and coverage."""
    df = _load_df_for_audit(csv_path_or_df)

    total = len(df)
    if total == 0:
        return {"total_records": 0, "authenticity_status": "EMPTY_DATASET", "warnings": ["Dataset has 0 records."]}

    def _pct(col: str) -> float:
        if col not in df.columns:
            return 0.0
        vals = df[col].astype(str).str.strip()
        valid = (vals != "") & (~vals.str.lower().isin(["nan", "none", "n/a"]))
        return round(float(valid.mean() * 100.0), 2)

    def _nunique(col: str) -> int:
        if col not in df.columns:
            return 0
        vals = df[col].astype(str).str.strip()
        vals = vals[(vals != "") & (~vals.str.lower().isin(["nan", "none", "n/a"]))]
        return int(vals.nunique())

    is_syn_col = df.get("is_synthetic")
    explicit_syn = (
        int(is_syn_col.astype(str).str.lower().isin(["true", "1", "yes"]).sum())
        if is_syn_col is not None else 0
    )
    ver_col = df.get("metadata_verified")
    verified_cnt = (
        int(ver_col.astype(str).str.lower().isin(["true", "1", "yes"]).sum())
        if ver_col is not None else 0
    )
    fam_ver_col = df.get("family_id_verified")
    cit_ver_col = df.get("citations_verified")
    verified_fam_cnt = (
        int(
            (
                fam_ver_col.astype(str).str.lower().isin(["true", "1", "yes"])
                & (df.get("family_id", pd.Series([""] * total)).astype(str).str.strip() != "")
            ).sum()
        )
        if fam_ver_col is not None else 0
    )
    verified_cit_cnt = (
        int(cit_ver_col.astype(str).str.lower().isin(["true", "1", "yes"]).sum())
        if cit_ver_col is not None else 0
    )
    pids = df["patent_id"].astype(str) if "patent_id" in df.columns else pd.Series([], dtype=str)
    syn_id_cnt = int(pids.str.startswith("SYN-").sum())
    # Detect legacy fabricated arithmetic IDs (US10000000B2, US10000137B2, ...) paired with generic assignee
    legacy_fake_cnt = 0
    if "assignee" in df.columns:
        legacy_fake_cnt = int((df["assignee"].astype(str) == "USPTO Published Assignee").sum())

    warnings: List[str] = []
    if explicit_syn > 0 or syn_id_cnt > 0:
        warnings.append(f"Contains {max(explicit_syn, syn_id_cnt)} synthetic demonstration records.")
    if legacy_fake_cnt > 0:
        warnings.append(f"Detected {legacy_fake_cnt} records with legacy placeholder assignee 'USPTO Published Assignee'; re-ingest with download_uspto.py.")
    if _pct("claims") == 0.0:
        warnings.append("Claims column is empty (0.0% coverage).")
    if _pct("priority_date") == 0.0 and _pct("filing_date") == 0.0 and _pct("publication_date") == 0.0:
        warnings.append("No priority, filing, or publication dates populated.")
    if _pct("priority_date") == 0.0:
        warnings.append("Priority dates unavailable (0.0% populated; filing_date used where available).")
    if _pct("family_id") == 0.0 or verified_fam_cnt == 0:
        warnings.append("No verified patent family_id metadata populated (0 verified families).")
    if _pct("assignee") == 0.0:
        warnings.append("Assignee metadata unavailable (0.0% populated in source dataset).")
    if verified_cit_cnt == 0 and _pct("cited_patents") == 0.0 and _pct("cited_by_patents") == 0.0:
        warnings.append("Citation links (cited_patents / cited_by_patents) unavailable (0.0% verified).")

    if explicit_syn > 0 or syn_id_cnt > 0 or legacy_fake_cnt > 0:
        status = "SYNTHETIC_OR_PLACEHOLDER_CORPUS"
    elif verified_cnt == total and _pct("cpc_class") > 0 and (_pct("filing_date") > 0 or _pct("publication_date") > 0):
        status = "VERIFIED_PATENT_CORPUS"
    else:
        status = "PARTIAL_UNVERIFIED_CORPUS"

    unique_records = _nunique("patent_id") or total
    unique_publications = _nunique("publication_number")
    unique_applications = _nunique("application_number")
    unique_verified_families = (
        int(
            df.loc[
                fam_ver_col.astype(str).str.lower().isin(["true", "1", "yes"])
                & (df["family_id"].astype(str).str.strip() != ""),
                "family_id",
            ]
            .astype(str)
            .str.strip()
            .nunique()
        )
        if (fam_ver_col is not None and "family_id" in df.columns)
        else 0
    )

    coverage_pct = {
        "title": _pct("title"),
        "abstract": _pct("abstract"),
        "description": _pct("description"),
        "claims": _pct("claims"),
        "cpc_class": _pct("cpc_class"),
        "ipc_section": _pct("ipc_section"),
        "publication_number": _pct("publication_number"),
        "application_number": _pct("application_number"),
        "filing_date": _pct("filing_date"),
        "publication_date": _pct("publication_date"),
        "priority_date": _pct("priority_date"),
        "assignee": _pct("assignee"),
        "family_id": _pct("family_id"),
        "cited_patents": _pct("cited_patents"),
        "cited_by_patents": _pct("cited_by_patents"),
        "source_url": _pct("source_url"),
        "source_dataset": _pct("source_dataset"),
        "retrieved_at_utc": _pct("retrieved_at_utc"),
    }

    # Check synthetic vs real separation, missing/duplicate records, pub IDs, source URLs, and dates
    syn_mask = pd.Series(False, index=df.index)
    if is_syn_col is not None:
        syn_mask = syn_mask | is_syn_col.astype(str).str.lower().isin(["true", "1", "yes"])
    if "patent_id" in df.columns:
        syn_mask = syn_mask | pids.str.startswith("SYN-")
    syn_row_count = int(syn_mask.sum())
    real_row_count = int(total - syn_row_count)
    mixed_syn_real = syn_row_count > 0 and real_row_count > 0
    if mixed_syn_real:
        warnings.append(
            f"MIXED CORPUS VIOLATION: {syn_row_count} synthetic and {real_row_count} real rows coexist in the same dataset."
        )

    missing_title = int((df.get("title", pd.Series([""] * total)).astype(str).str.strip() == "").sum())
    missing_abstract = int((df.get("abstract", pd.Series([""] * total)).astype(str).str.strip() == "").sum())
    dup_patent_ids = int(df["patent_id"].astype(str).str.strip().duplicated().sum()) if "patent_id" in df.columns else 0
    pub_series = df.get("publication_number", pd.Series([""] * total)).astype(str).str.strip()
    non_empty_pubs = pub_series[pub_series != ""]
    dup_pub_numbers = int(non_empty_pubs.duplicated().sum())
    abs_series = df.get("abstract", pd.Series([""] * total)).astype(str).str.strip().str.lower()
    non_empty_abs = abs_series[abs_series != ""]
    dup_abstracts = int(non_empty_abs.duplicated().sum())

    if dup_patent_ids > 0:
        warnings.append(f"Detected {dup_patent_ids} duplicate patent_id rows.")
    if dup_abstracts > 0:
        warnings.append(f"Detected {dup_abstracts} duplicate abstract texts.")

    pub_id_targets = non_empty_pubs if len(non_empty_pubs) > 0 else pids
    valid_pub_ids = int(sum(1 for x in pub_id_targets if verify_publication_identifier(x)))
    invalid_pub_ids = int(len(pub_id_targets) - valid_pub_ids)

    url_series = df.get("source_url", pd.Series([""] * total)).astype(str).str.strip()
    valid_urls = 0
    invalid_urls = 0
    matched_url_ids = 0
    for idx_u, raw_u in enumerate(url_series):
        if not raw_u:
            continue
        ref_id = pub_series.iloc[idx_u] or (pids.iloc[idx_u] if len(pids) > idx_u else "")
        u_chk = verify_source_url(raw_u, ref_id)
        if u_chk["valid_format"]:
            valid_urls += 1
            if u_chk["matches_identifier"]:
                matched_url_ids += 1
        else:
            invalid_urls += 1

    if invalid_urls > 0:
        warnings.append(f"Detected {invalid_urls} malformed source_url entries.")

    return {
        "total_records": total,
        "unique_records": unique_records,
        "unique_publications": unique_publications,
        "unique_applications": unique_applications,
        "unique_verified_families": unique_verified_families,
        "verified_family_records": verified_fam_cnt,
        "verified_citation_records": verified_cit_cnt,
        "authenticity_status": status,
        "verified_metadata_records": verified_cnt,
        "synthetic_records": max(explicit_syn, syn_id_cnt),
        "real_records": real_row_count,
        "mixed_synthetic_and_real": mixed_syn_real,
        "legacy_placeholder_records": legacy_fake_cnt,
        "missing_title_count": missing_title,
        "missing_abstract_count": missing_abstract,
        "duplicate_patent_id_count": dup_patent_ids,
        "duplicate_publication_number_count": dup_pub_numbers,
        "duplicate_abstract_count": dup_abstracts,
        "valid_publication_identifiers": valid_pub_ids,
        "invalid_publication_identifiers": invalid_pub_ids,
        "valid_source_urls": valid_urls,
        "invalid_source_urls": invalid_urls,
        "url_identifier_matches": matched_url_ids,
        "coverage_pct": coverage_pct,
        "unavailable_fields": [k for k, v in coverage_pct.items() if v == 0.0],
        "warnings": warnings,
    }


def audit_dataset_quality(
    csv_path_or_df,
    queries_path: Optional[str] = None,
    qrels_path: Optional[str] = None,
) -> Dict:
    """Comprehensive dataset quality & provenance audit covering real/synthetic split, IDs, URLs, dates, duplicates, and label origins."""
    audit = validate_patent_dataset(csv_path_or_df)
    label_origins: List[str] = []
    if queries_path and os.path.exists(queries_path):
        try:
            with open(queries_path, "r", encoding="utf-8") as f:
                q_list = json.load(f)
            label_origins.extend(
                str(q.get("relevance_label_origin", "unspecified"))
                for q in q_list
                if isinstance(q, dict)
            )
        except Exception:
            pass
    if qrels_path and os.path.exists(qrels_path):
        try:
            with open(qrels_path, "r", encoding="utf-8") as f:
                q_store = json.load(f)
            for j in q_store.get("judgments", []):
                label_origins.append(str(j.get("review_status", "unspecified")))
        except Exception:
            pass
    audit["relevance_label_origins"] = sorted(set(label_origins)) if label_origins else ["unspecified"]
    return audit


def download_and_format(
    n_samples: int = 1000,
    out_path: str = "data/uspto_patents_large.csv",
    source: str = "auto",
    api_key: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """Download USPTO patent records from the highest-provenance available source.

    Order when `source="auto"`:
    1. PatentsView API v1 (if `api_key` or `PATENTSVIEW_API_KEY` is configured)
    2. Hugging Face `HUPD/hupd` (full USPTO application metadata & claims)
    3. Hugging Face `ccdv/patent-classification` (abstract + IPC section only; no fabricated fields)
    """
    out_df: Optional[pd.DataFrame] = None
    used_source = ""
    source_url = ""
    verified = False

    if source in ("auto", "patentsview"):
        try:
            out_df = fetch_from_patentsview(n_samples=n_samples, api_key=api_key)
            if out_df is not None and not out_df.empty:
                used_source = "uspto:patentsview_v1"
                source_url = "https://search.patentsview.org/api/v1/patent/"
                verified = True
        except Exception as exc:
            print(f"PatentsView fetch skipped/failed: {exc}")
            if source == "patentsview":
                return None

    if out_df is None and source in ("auto", "hupd"):
        try:
            out_df = fetch_from_hupd(n_samples=n_samples)
            if out_df is not None and not out_df.empty:
                used_source = "hf:HUPD/hupd"
                source_url = "https://huggingface.co/datasets/HUPD/hupd"
                verified = True
        except Exception as exc:
            print(f"HUPD fetch skipped/failed: {exc}")
            if source == "hupd":
                return None

    if out_df is None and source in ("auto", "ccdv"):
        try:
            out_df = fetch_from_ccdv_abstracts(n_samples=n_samples)
            if out_df is not None and not out_df.empty:
                used_source = "hf:ccdv/patent-classification"
                source_url = "https://huggingface.co/datasets/ccdv/patent-classification"
                verified = False
        except Exception as exc:
            print(f"ccdv/patent-classification download error: {exc}")
            return None

    if out_df is None or out_df.empty:
        print("No patent records could be retrieved.")
        return None

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    out_df.to_csv(out_path, index=False)
    _write_provenance_manifest(out_path, out_df, used_source, source_url, verified)
    print(f"Saved {len(out_df)} patent records ({used_source}, metadata_verified={verified}) to {out_path}")
    return out_df


if __name__ == "__main__":
    download_and_format(1000, "data/uspto_patents_large.csv", source="auto")
