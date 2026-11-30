from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

def sha256_file(path: str) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def create_manifest(
    source_path: str,
    source_name: str,
    retrieval_date: str | None = None,
    record_count: int | None = None,
) -> dict:
    p = Path(source_path).resolve()
    return {
        "source_file": str(p),
        "source_dataset": p.name,
        "metadata_source": source_name,
        "source_sha256": sha256_file(str(p)),
        "source_retrieved_at_utc": retrieval_date or None,
        "manifest_created_at_utc": datetime.now(timezone.utc).isoformat(),
        "record_count": record_count,
        "provenance_note": (
            "The hash identifies the exact source file processed. "
            "The retrieval timestamp is supplied by the operator when known; "
            "it is not inferred from patent dates."
        ),
    }

def write_manifest(path: str, manifest: dict) -> None:
    Path(path).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
