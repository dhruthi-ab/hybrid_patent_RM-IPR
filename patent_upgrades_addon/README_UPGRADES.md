# Hybrid Patent RM-IPR — Additive Upgrade Pack

This pack is deliberately **additive**. It does not overwrite or modify any existing file in
`hybrid_patent_RM-IPR`.

## What is included

1. Patent-family grouping / de-duplication
2. CPC / IPC filtering
3. Citation-network analysis
4. Temporal prior-art filtering
5. Multi-reference claim-coverage analysis
6. Evidence provenance
7. Calibrated research-confidence scoring
8. Retrieval explainability
9. Human relevance feedback
10. Optional persistent vector index adapter

## Important

The original repository can remain untouched. Copy the `patent_upgrades` folder and the
standalone `upgraded_app.py` into the root of your existing repository.

Run the original application exactly as before:

    streamlit run app.py

Run the additive upgrade dashboard separately:

    streamlit run upgraded_app.py

The original `app.py`, `search_engine.py`, data files, models, cache and requirements are not
replaced by this pack.

## Dataset compatibility

The original project requires `patent_id`, `title`, and `abstract`, and already supports
optional `claims`, `ipc_section`, `cpc_class`, and `source_url` fields.

For the new analytical features, the code recognizes several common aliases:

- family: `family_id`, `simple_family_id`, `patent_family_id`, `family`
- priority: `priority_date`, `earliest_priority_date`, `priority`
- publication: `publication_date`, `pub_date`
- filing: `filing_date`, `application_date`
- CPC: `cpc_class`, `cpc`, `cpc_codes`
- IPC: `ipc_class`, `ipc_section`, `ipc`
- citations: `citation_ids`, `citations`, `backward_citations`, `cited_patents`
- forward citations: `forward_citations`, `cited_by`, `forward_citation_ids`

If family/date/citation metadata is absent, the relevant feature reports that it cannot make a
verified determination rather than silently inventing metadata.

## Legal/research boundary

The claim-coverage module is an analytical research aid. It does not determine legal
anticipation, infringement, obviousness, or patentability. Single-reference coverage and
multi-reference coverage are intentionally reported separately.
