# Implementation guide — Priority 4

1. Keep the existing project files unchanged.
2. Copy `claim_evidence_upgrade/` into the repository root.
3. Install `requirements-priority4.txt`.
4. Use `ClaimEvidenceSearch` for the new claim-evidence workflow.
5. If integrating with Streamlit, create a separate dashboard entry point rather than editing the original `app.py`.

Recommended data fields for source-backed evidence:

- `patent_id`
- `title`
- `abstract`
- `claims`
- `description` when available
- `source_url` when available

If only abstract text is available, the result says `Abstract` as the source field. Missing fields are never fabricated.

The current repository's implementation uses the top retrieved patent for its claim chart; this add-on follows the same scope. For stronger research use, a future version should compare each claim element against the top N independently sourced patents.
