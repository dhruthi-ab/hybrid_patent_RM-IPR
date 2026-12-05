"""Automated Verification & Unit Test Suite for Hybrid AI Patent Retrieval Platform."""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from annotation_workflow import (
    adjudicate_dual_reviewers,
    export_blind_annotation_pack,
    import_reviewer_csv,
    resolve_adjudicated_judgments,
    validate_independent_double_review,
    validate_reviewer_grade,
    validate_reviewer_id,
    verify_identical_blind_packs,
)
from claim_mapper import (
    ClaimConfidenceCalibrator,
    LEGAL_DISCLAIMER,
    build_patent_explanations,
    classify_element_match,
    compute_technical_element_overlap,
    evaluate_alternative_thresholds,
    evaluate_claim_mapping_pipeline,
    evaluate_claim_thresholds,
    evaluate_external_claim_validation,
    extract_invention_elements,
    load_claim_validation_metadata,
    split_claim_dataset_leak_free,
)
from download_uspto import (
    _extract_authoritative_family,
    _extract_verified_priority_date,
    _format_google_patent_url,
    clean_extracted_title,
    fetch_from_ccdv_abstracts,
    fetch_patentsview_citations,
    normalize_patent_text,
    validate_patent_dataset,
)
from evaluator import (
    audit_benchmark_provenance,
    compute_average_precision,
    compute_ndcg_at_k,
    compute_paired_significance,
    compute_reciprocal_rank,
)
from query_analyzer import analyze_invention_query, refine_query_for_benchmark
from real_benchmark import (
    VALID_REVIEW_STATUSES,
    compute_graded_ndcg_at_k,
    compute_inter_annotator_kappa,
    merge_real_queries_with_qrels,
    save_human_qrel_judgment,
    verify_human_qrels_integrity,
)
from reproducibility import (
    compute_bootstrap_ci,
    compute_file_sha256,
    compute_paired_bootstrap_ci,
    load_experiment_config,
    set_global_seed,
    write_run_manifest,
)
from report_generator import (
    generate_html_report,
    generate_json_report,
    generate_markdown_report,
)
from run_authentic_experiments import run_isolated_authentic_experiments
from scale_benchmark import build_scaled_corpus_csv, run_scale_benchmark
from search_engine import (
    HybridPatentSearch,
    derive_patent_family_id,
    derive_patent_family_with_source,
    matches_cpc_hierarchy,
    minmax_scale,
    parse_cpc_hierarchy,
    patent_tokenize,
    validate_section_weights,
)
from trainer import PatentModelTrainer


class TestCoreUtilities(unittest.TestCase):
    def test_patent_tokenize_filters_boilerplate(self):
        tokens = patent_tokenize("A method comprising: wherein said sparse attention routes tokens.")
        self.assertNotIn("wherein", tokens)
        self.assertNotIn("said", tokens)
        self.assertNotIn("comprising", tokens)
        self.assertIn("sparse", tokens)
        self.assertIn("attention", tokens)
        self.assertEqual(patent_tokenize(None), [])

    def test_minmax_scale_edge_cases(self):
        self.assertEqual(len(minmax_scale(np.array([], dtype=np.float32))), 0)
        const = minmax_scale(np.array([3.0, 3.0, 3.0], dtype=np.float32))
        self.assertTrue(np.allclose(const, [0.0, 0.0, 0.0]))
        scaled = minmax_scale(np.array([10.0, 20.0, 30.0], dtype=np.float32))
        self.assertTrue(np.allclose(scaled, [0.0, 0.5, 1.0]))

    def test_validate_section_weights(self):
        norm = validate_section_weights({"title": 2.0, "abstract": 2.0, "description": 0.0, "claims": 4.0})
        self.assertAlmostEqual(sum(norm.values()), 1.0)
        self.assertAlmostEqual(norm["claims"], 0.5)
        with self.assertRaises(ValueError):
            validate_section_weights({"title": -0.1, "abstract": 1.0})
        with self.assertRaises(ValueError):
            validate_section_weights({"title": 0.0, "abstract": 0.0, "description": 0.0, "claims": 0.0})

    def test_download_uspto_provenance_and_no_fabricated_metadata(self):
        self.assertEqual(normalize_patent_text("Engine &# 39 ; s valve"), "Engine's valve")
        self.assertEqual(clean_extracted_title("A device for engine &# 39 ; s intake."), "Device For Engine'S Intake")
        self.assertEqual(_format_google_patent_url("US10872291B2"), "https://patents.google.com/patent/US10872291B2/en")
        self.assertEqual(_format_google_patent_url("CCDV-VAL-00001"), "")

        mock_df = pd.DataFrame([
            {"text": "a system for neural network &# 39 ; s quantization.", "label": 6},
            {"text": "solid state lithium sulfide battery electrolyte.", "label": 7},
        ])
        with patch("download_uspto.pd.read_parquet", return_value=mock_df):
            out = fetch_from_ccdv_abstracts(n_samples=2)
        self.assertIsNotNone(out)
        self.assertEqual(len(out), 2)
        self.assertTrue(all(pid.startswith("CCDV-VAL-") for pid in out["patent_id"]))
        self.assertTrue(all(c == "" for c in out["claims"]))
        self.assertTrue(all(c == "" for c in out["cpc_class"]))
        self.assertTrue(all(d == "" for d in out["filing_date"]))
        self.assertTrue(all(a == "" for a in out["assignee"]))
        self.assertFalse(bool(out["metadata_verified"].any()))


class TestEvaluationMetrics(unittest.TestCase):
    def test_ir_metrics(self):
        ranked = ["P1", "P2", "P3", "P4"]
        rel = {"P1", "P3"}
        self.assertAlmostEqual(compute_average_precision(ranked, rel), (1.0 + 2.0 / 3.0) / 2.0)
        self.assertAlmostEqual(compute_reciprocal_rank(ranked, rel), 1.0)
        self.assertAlmostEqual(compute_reciprocal_rank(["P2", "P3"], rel), 0.5)
        self.assertGreater(compute_ndcg_at_k(ranked, rel, k=4), 0.8)

    def test_paired_significance_and_fallbacks(self):
        sig = compute_paired_significance([0.81, 0.92, 0.69, 0.88, 0.95], [0.50, 0.60, 0.40, 0.55, 0.65])
        self.assertGreater(sig["delta_map"], 0.25)
        self.assertLess(sig["ttest_p"], 0.01)

        const_diff = compute_paired_significance([0.8, 0.9, 0.7, 0.85, 0.95], [0.5, 0.6, 0.4, 0.55, 0.65])
        self.assertAlmostEqual(const_diff["delta_map"], 0.3)

        identical = compute_paired_significance([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        self.assertEqual(identical["test_status"], "identical_vectors")

        small = compute_paired_significance([0.5], [0.4])
        self.assertEqual(small["test_status"], "insufficient_samples")

    def test_benchmark_provenance_and_disjoint_splits(self):
        queries_path = os.path.join(PROJECT_ROOT, "data", "benchmark_queries.json")
        if os.path.exists(queries_path):
            with open(queries_path, "r", encoding="utf-8") as f:
                queries = json.load(f)
            val_fams = {q["family_id"] for q in queries if q.get("split") == "val"}
            test_fams = {q["family_id"] for q in queries if q.get("split") == "test"}
            self.assertGreater(len(val_fams), 0)
            self.assertGreater(len(test_fams), 0)
            self.assertEqual(len(val_fams.intersection(test_fams)), 0)


class TestQueryAnalyzerAndClaimMapper(unittest.TestCase):
    def test_query_analysis_detects_vague_and_missing(self):
        res = analyze_invention_query(
            title="Smart Bottle",
            abstract="A smart and novel efficient bottle for tracking water.",
        )
        vague_terms = {v["term"] for v in res["vague_terms"]}
        self.assertIn("smart", vague_terms)
        self.assertIn("novel", vague_terms)
        self.assertTrue(len(res["missing_aspects"]) >= 2)
        self.assertTrue(len(res["alternative_terms"]) >= 1)
        self.assertIn("drinking vessel", res["suggested_query"].lower())

        empty_res = analyze_invention_query()
        self.assertEqual(empty_res["quality_score"], 0)
        self.assertEqual(empty_res["suggested_query"], "")

    def test_extract_invention_elements(self):
        elems = extract_invention_elements(
            title="Solid-State Battery",
            abstract="A lithium cell uses a ceramic sulfide separator.",
            claims="1. A cell comprising: a silicon nanowire anode; a sulfide ceramic electrolyte; and an elastic fluoroelastomer buffer layer.",
        )
        self.assertGreaterEqual(len(elems), 3)
        self.assertEqual(elems[0]["element_id"], "E1")
        self.assertEqual(classify_element_match(0.80, 0.60), "Exact")
        self.assertEqual(classify_element_match(0.50, 0.15), "Partial")
        self.assertEqual(classify_element_match(0.20, 0.05), "Missing")


class TestTrainerLeakageGuards(unittest.TestCase):
    def test_load_and_audit_blocks_test_leakage_and_duplicates(self):
        tmp_dir = tempfile.mkdtemp()
        queries_path = os.path.join(tmp_dir, "queries.json")
        pairs_path = os.path.join(tmp_dir, "pairs.json")

        with open(queries_path, "w", encoding="utf-8") as f:
            json.dump([
                {"query_id": "Q_VAL", "query": "val query alpha", "family_id": "FAM_VAL_1", "split": "val"},
                {"query_id": "Q_VAL_2", "query": "val query beta", "family_id": "FAM_VAL_2", "split": "val"},
                {"query_id": "Q_TEST", "query": "secret test query", "family_id": "FAM_TEST_1", "split": "test"},
            ], f)

        with open(pairs_path, "w", encoding="utf-8") as f:
            json.dump([
                {"query_id": "Q_VAL", "family_id": "FAM_VAL_1", "anchor": "val query alpha", "positive": "pos doc 1", "negative": "neg doc 1"},
                {"query_id": "Q_VAL", "family_id": "FAM_VAL_1", "anchor": "val query alpha", "positive": "pos doc 1", "negative": "neg doc 1"},  # duplicate
                {"query_id": "Q_VAL_2", "family_id": "FAM_VAL_2", "anchor": "val query beta", "positive": "pos doc 2", "negative": "neg doc 2"},
                {"query_id": "Q_VAL_2", "family_id": "FAM_VAL_2", "anchor": "val query beta", "positive": "same text", "negative": "same text"},  # degenerate
                {"query_id": "Q_TEST", "family_id": "FAM_TEST_1", "anchor": "secret test query", "positive": "pos test", "negative": "neg test"},  # leakage
            ], f)

        trainer = PatentModelTrainer(output_dir=os.path.join(tmp_dir, "model"))
        grouped, audit = trainer.load_and_audit_triplets(pairs_path, benchmark_queries_path=queries_path)
        self.assertEqual(audit["dropped_duplicates"], 1)
        self.assertEqual(audit["dropped_degenerate"], 1)
        self.assertEqual(audit["dropped_test_leakage"], 1)
        self.assertEqual(audit["retained_examples"], 2)

        train_ex, val_ex = trainer._split_by_group(grouped, val_split=0.5, seed=42)
        self.assertEqual(len(train_ex), 1)
        self.assertEqual(len(val_ex), 1)
        self.assertNotEqual(train_ex[0].texts[0], val_ex[0].texts[0])


class TestHybridSearchEngineAndPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo_csv = os.path.join(PROJECT_ROOT, "data", "patents_demo.csv")
        cls.tmp_cache = tempfile.mkdtemp()
        cls.engine = HybridPatentSearch(
            csv_path=cls.demo_csv,
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            cache_dir=cls.tmp_cache,
            enable_cross_encoder=False,
        )

    def test_input_validation_errors(self):
        with self.assertRaises(FileNotFoundError):
            HybridPatentSearch("nonexistent_file_123.csv")
        with self.assertRaises(ValueError):
            self.engine.search("hydration", lexical_weight=1.5)
        with self.assertRaises(ValueError):
            self.engine.search("hydration", retrieval_scope="invalid_scope")
        empty_df, empty_meta = self.engine.search("   ")
        self.assertTrue(empty_df.empty)
        self.assertEqual(empty_meta, {})

    def test_missing_metadata_not_fabricated_and_strict_filtering(self):
        tmp_csv = os.path.join(self.tmp_cache, "minimal_meta.csv")
        pd.DataFrame([
            {"patent_id": "US1000001A1", "title": "Battery Separator", "abstract": "Ceramic sulfide separator."},
            {"patent_id": "US1000001B2", "title": "Battery Separator Grant", "abstract": "Ceramic sulfide separator grant."},
            {"patent_id": "US2000002B2", "title": "Neural Attention Core", "abstract": "Sparse attention routing."},
        ]).to_csv(tmp_csv, index=False)

        eng = HybridPatentSearch(tmp_csv, cache_dir=self.tmp_cache, enable_cross_encoder=False)
        # Missing metadata remains empty, never fabricated as G06F / General Technology
        self.assertTrue((eng.patents["cpc_class"] == "").all())
        self.assertTrue((eng.patents["ipc_section"] == "").all())

        # Strict CPC filter with no matches must return empty DataFrame, NOT unfiltered fallback
        no_match_df, no_match_meta = eng.search("battery separator", cpc_filter="H01M")
        self.assertTrue(no_match_df.empty)
        self.assertFalse(no_match_meta["filter_matched"])
        self.assertEqual(no_match_meta["filtered_count"], 0)

        # Family deduplication collapses US1000001A1 and US1000001B2 (same family US1000001)
        self.assertEqual(derive_patent_family_id({"patent_id": "US1000001A1"}), "US1000001")
        dedup_df, dedup_meta = eng.search("ceramic sulfide battery separator", top_k=3, deduplicate_families=True)
        self.assertEqual(len(dedup_df), 2)
        self.assertEqual(dedup_meta["families_collapsed"], 1)

        raw_df, raw_meta = eng.search("ceramic sulfide battery separator", top_k=3, deduplicate_families=False)
        self.assertEqual(len(raw_df), 3)
        self.assertEqual(raw_meta["families_collapsed"], 0)

    def test_hierarchical_cpc_temporal_filtering_and_citations(self):
        # Verify CPC hierarchy boundary matching
        parsed = parse_cpc_hierarchy("G06N 3/08")
        self.assertEqual(parsed["section"], "G")
        self.assertEqual(parsed["class"], "G06")
        self.assertEqual(parsed["subclass"], "G06N")
        self.assertEqual(parsed["group"], "G06N3")
        self.assertEqual(parsed["subgroup"], "G06N3/08")
        self.assertTrue(matches_cpc_hierarchy("G06N 3/08", "G06"))
        self.assertTrue(matches_cpc_hierarchy("G06N 3/08", "G06N"))
        self.assertFalse(matches_cpc_hierarchy("G06F 21/72", "G06N"))
        self.assertFalse(matches_cpc_hierarchy("A61B 5/14", "G06"))

        tmp_csv = os.path.join(self.tmp_cache, "temporal_cit.csv")
        pd.DataFrame([
            {
                "patent_id": "US_OLD",
                "title": "Lithium Sulfide Cell",
                "abstract": "Solid state electrolyte separator.",
                "cpc_class": "H01M 10/0562",
                "priority_date": "2019-01-10",
                "filing_date": "2020-01-10",
                "publication_date": "2021-07-10",
                "cited_patents": "",
            },
            {
                "patent_id": "US_MID",
                "title": "Silicon Anode Battery",
                "abstract": "Silicon nanowire solid electrolyte.",
                "cpc_class": "H01M 10/0562",
                "priority_date": "2021-05-01",
                "filing_date": "2022-05-01",
                "publication_date": "2023-11-01",
                "cited_patents": "US_OLD",
            },
            {
                "patent_id": "US_UNDATED",
                "title": "Undated Solid Electrolyte",
                "abstract": "Solid electrolyte battery composition.",
                "cpc_class": "H01M 10/05",
                "priority_date": "",
                "filing_date": "",
                "publication_date": "",
                "cited_patents": "US_OLD",
            },
        ]).to_csv(tmp_csv, index=False)

        eng = HybridPatentSearch(tmp_csv, cache_dir=self.tmp_cache, enable_cross_encoder=False)

        # Priority/filing cutoff excludes US_MID (priority 2021-05-01) and undated US_UNDATED
        res_p, meta_p = eng.search(
            "solid electrolyte", top_k=5, cutoff_date="2020-12-31", date_basis="priority_or_filing", include_undated=False
        )
        self.assertEqual(res_p["patent_id"].tolist(), ["US_OLD"])
        self.assertEqual(meta_p["temporal_stats"]["excluded_post_cutoff"], 1)
        self.assertEqual(meta_p["temporal_stats"]["undated_excluded"], 1)

        # Publication date cutoff excludes US_OLD too (published 2021-07-10 > 2020-12-31)
        res_pub, meta_pub = eng.search(
            "solid electrolyte", top_k=5, cutoff_date="2020-12-31", date_basis="publication", include_undated=False
        )
        self.assertTrue(res_pub.empty)
        self.assertFalse(meta_pub["filter_matched"])

        # Citation network captures direct link (US_MID -> US_OLD) and co-citation (US_MID & US_UNDATED share US_OLD)
        cit = eng.get_citation_network(["US_OLD", "US_MID", "US_UNDATED"])
        self.assertIn({"citing": "US_MID", "cited": "US_OLD"}, cit["direct_links"])
        self.assertEqual(len(cit["co_citations"]), 1)
        self.assertEqual(cit["co_citations"][0]["shared_cited_patents"], ["US_OLD"])

        # Legal eligibility vs retrieval window separation
        # US_MID (priority 2021-05-01, pub 2023-11-01) is NOT published before 2022-06-01,
        # but IS conditionally eligible under §102(a)(2) (earlier priority than 2022-06-01).
        res_pub_elig, _ = eng.search(
            "solid electrolyte",
            top_k=5,
            target_priority_date="2022-06-01",
            eligibility_mode="published_before_priority",
            include_undated=False,
        )
        self.assertEqual(res_pub_elig["patent_id"].tolist(), ["US_OLD"])

        res_filing_elig, _ = eng.search(
            "solid electrolyte",
            top_k=5,
            target_priority_date="2022-06-01",
            eligibility_mode="earlier_filing_or_published",
            include_undated=False,
        )
        self.assertEqual(set(res_filing_elig["patent_id"].tolist()), {"US_OLD", "US_MID"})
        mid_row = res_filing_elig[res_filing_elig["patent_id"] == "US_MID"].iloc[0]
        self.assertIn("Conditional", mid_row["temporal_eligibility"])

    def test_exact_cpc_mode_boost_family_sources_and_dataset_validator(self):
        self.assertTrue(matches_cpc_hierarchy("H01M 10/0562", "H01M", match_mode="hierarchical"))
        self.assertFalse(matches_cpc_hierarchy("H01M 10/0562", "H01M", match_mode="exact"))
        self.assertTrue(matches_cpc_hierarchy("H01M 10/0562", "H01M 10/0562", match_mode="exact"))

        fam_pri, src_pri = derive_patent_family_with_source({"patent_id": "US999", "priority_number": "PCT/US2021/001"})
        self.assertEqual(fam_pri, "PRI:PCT/US2021/001")
        self.assertEqual(src_pri, "fallback_priority_number")

        tmp_csv = os.path.join(self.tmp_cache, "boost_test.csv")
        pd.DataFrame([
            {
                "patent_id": "US_A1",
                "title": "Rechargeable Lithium Battery Module",
                "abstract": "Rechargeable lithium battery power circuit.",
                "cpc_class": "H01M 10/0562",
                "ipc_section": "H - Electricity",
                "family_id": "FAM_1",
                "metadata_verified": "True",
                "filing_date": "2020-01-01",
                "claims": "1. A rechargeable lithium battery circuit.",
            },
            {
                "patent_id": "US_A2",
                "title": "Rechargeable Lithium Battery Variant",
                "abstract": "Rechargeable lithium battery power circuit variant.",
                "cpc_class": "H01M 10/0562",
                "ipc_section": "H - Electricity",
                "family_id": "FAM_1",
                "metadata_verified": "True",
                "filing_date": "2020-02-01",
                "claims": "1. A rechargeable lithium battery circuit.",
            },
            {
                "patent_id": "US_B1",
                "title": "Rechargeable Lithium Battery Pack",
                "abstract": "Rechargeable lithium battery power circuit.",
                "cpc_class": "G06F 1/26",
                "ipc_section": "G - Physics & Computing",
                "family_id": "FAM_2",
                "metadata_verified": "True",
                "filing_date": "2020-03-01",
                "claims": "1. A rechargeable lithium battery circuit.",
            },
        ]).to_csv(tmp_csv, index=False)

        audit = validate_patent_dataset(tmp_csv)
        self.assertEqual(audit["authenticity_status"], "VERIFIED_PATENT_CORPUS")

        eng = HybridPatentSearch(tmp_csv, cache_dir=self.tmp_cache, enable_cross_encoder=False)
        res_boost, meta_boost = eng.search(
            "rechargeable battery",
            top_k=3,
            cpc_boost_codes="H01M 10/0562",
            cpc_boost_weight=0.25,
            deduplicate_families=True,
            max_per_family=2,
        )
        self.assertTrue(meta_boost["classification_boost_applied"])
        self.assertIn(res_boost.iloc[0]["patent_id"], {"US_A1", "US_A2"})
        self.assertEqual(res_boost.iloc[0]["family_id"], "FAM_1")
        self.assertEqual(res_boost.iloc[2]["patent_id"], "US_B1")
        self.assertGreater(res_boost.iloc[0]["classification_boost"], 0.2)
        self.assertEqual(len(res_boost), 3)  # max_per_family=2 keeps both FAM_1 members + FAM_2

    def test_tokenizer_aware_cross_encoder_truncation(self):
        class FakeTokenizer:
            model_max_length = 20

            def encode(self, text, add_special_tokens=False):
                return list(range(len(str(text).split())))

            def decode(self, ids, skip_special_tokens=True):
                return " ".join(f"tok{i}" for i in ids)

        class FakeCrossEncoder:
            max_length = 20
            tokenizer = FakeTokenizer()

        prev = self.engine._cross_encoder
        try:
            self.engine._cross_encoder = FakeCrossEncoder()
            q_out, d_out = self.engine._build_cross_encoder_pair(" ".join(["q"] * 30), " ".join(["d"] * 100))
            self.assertLessEqual(len(q_out.split()) + len(d_out.split()) + 3, 20)
        finally:
            self.engine._cross_encoder = prev

    def test_section_aware_vs_whole_document_and_rrf(self):
        tmp_csv = os.path.join(self.tmp_cache, "sec_test.csv")
        pd.DataFrame([
            {
                "patent_id": "US001",
                "title": "Sparse Transformer Architecture",
                "abstract": "Dynamic routing gates partition attention blocks.",
                "description": "Detailed hardware matrix tiles compute factorized projections.",
                "claims": "1. A processor comprising dynamic gating logic and sparse memory blocks.",
                "ipc_section": "G - Physics & Computing",
                "cpc_class": "G06N",
                "source_url": "https://patents.google.com/patent/US001/en",
            },
            {
                "patent_id": "US002",
                "title": "Solid State Lithium Cell",
                "abstract": "Ceramic sulfide separator with silicon nanowire anode.",
                "description": "Elastic fluoroelastomer interlayer suppresses lithium dendrites.",
                "claims": "1. A battery comprising silicon nanowires and ceramic sulfide electrolyte.",
                "ipc_section": "H - Electricity",
                "cpc_class": "H01M",
                "source_url": "https://patents.google.com/patent/US002/en",
            },
        ]).to_csv(tmp_csv, index=False)

        eng = HybridPatentSearch(tmp_csv, cache_dir=self.tmp_cache, enable_cross_encoder=False)
        res_sec, meta_sec = eng.search(
            "silicon nanowires ceramic sulfide electrolyte battery",
            top_k=2,
            mode="hybrid_weighted",
            retrieval_scope="section_aware",
            section_weights={"title": 0.1, "abstract": 0.2, "description": 0.2, "claims": 0.5},
        )
        self.assertEqual(res_sec.iloc[0]["patent_id"], "US002")
        for col in ("title_score", "abstract_score", "description_score", "claims_score"):
            self.assertIn(col, res_sec.columns)
        self.assertIn("35 U.S.C.", meta_sec["disclaimer"])

        # Strict CPC filtering works cleanly
        cpc_df, cpc_meta = eng.search("dynamic gating", cpc_filter="G06N")
        self.assertEqual(len(cpc_df), 1)
        self.assertEqual(cpc_df.iloc[0]["patent_id"], "US001")
        self.assertTrue(cpc_meta["filter_matched"])

        res_rrf, _ = eng.search(
            "dynamic gating sparse memory blocks",
            top_k=2,
            mode="hybrid_rrf",
            rrf_k=40,
            rrf_lexical_weight=0.6,
        )
        self.assertEqual(res_rrf.iloc[0]["patent_id"], "US001")

    def test_end_to_end_explainability_and_reports(self):
        q = "connected drinking bottle capacitive fluid sensor mobile hydration reminders"
        res_df, novelty = self.engine.search(q, top_k=3, mode="hybrid_weighted", include_section_scores=True)
        self.assertEqual(len(res_df), 3)

        elems = extract_invention_elements(
            title="Smart Hydration Bottle",
            abstract="A connected drinking bottle measures fluid volume with sensors and sends mobile alerts.",
        )
        exps = build_patent_explanations(q, elems, res_df, self.engine.model, retrieval_mode="hybrid_weighted")
        self.assertEqual(len(exps), 3)
        self.assertEqual(exps[0]["disclaimer"], LEGAL_DISCLAIMER)
        self.assertTrue(len(exps[0]["reasons"]) >= 2)
        self.assertTrue(len(exps[0]["supporting_passages"]) >= 1)

        cfg = {"mode": "hybrid_weighted", "retrieval_scope": "whole_document", "lexical_weight": 0.5, "model_name": "MiniLM"}
        md = generate_markdown_report("Smart Hydration Bottle", q, cfg, novelty, exps, elems)
        html_out = generate_html_report("Smart Hydration Bottle", q, cfg, novelty, exps, elems)
        json_out = generate_json_report("Smart Hydration Bottle", q, cfg, novelty, exps, elems)
        self.assertIn("Patent Prior-Art", md)
        self.assertIn("35 U.S.C.", html_out)
        parsed = json.loads(json_out)
        self.assertEqual(len(parsed["retrieved_patents"]), 3)

        refined = refine_query_for_benchmark("smart hydration bottle sensor", self.engine)
        self.assertGreater(len(refined), len("smart hydration bottle sensor"))

        # Verify provenance audit runs cleanly
        queries_path = os.path.join(PROJECT_ROOT, "data", "benchmark_queries.json")
        if os.path.exists(queries_path):
            with open(queries_path, "r", encoding="utf-8") as f:
                qs = json.load(f)
            prov = audit_benchmark_provenance(self.engine, qs, queries_path)
            self.assertTrue(prov["is_synthetic_benchmark"])
            self.assertEqual(prov["val_test_family_overlap"], 0)

    def test_authoritative_family_priority_date_citations_and_claim_calibration(self):
        # Priority 1: application_id is NOT treated as an authoritative family_id
        fam_empty, src_empty, ver_empty = _extract_authoritative_family({"application_id": "16/123456"})
        self.assertEqual(fam_empty, "")
        self.assertEqual(src_empty, "unavailable")
        self.assertFalse(ver_empty)

        fam_docdb, src_docdb, ver_docdb = _extract_authoritative_family({"docdb_family_id": "7654321"})
        self.assertEqual(fam_docdb, "7654321")
        self.assertEqual(src_docdb, "docdb_family_id")
        self.assertTrue(ver_docdb)

        # Priority 2: filing_date is NOT copied into priority_date
        p_dt, p_stat = _extract_verified_priority_date({"filing_date": "2021-01-15"})
        self.assertEqual(p_dt, "")
        self.assertEqual(p_stat, "unavailable")

        p_dt2, p_stat2 = _extract_verified_priority_date({"foreign_priority": [{"filing_date": "2020-03-01"}]})
        self.assertEqual(p_dt2, "2020-03-01")
        self.assertEqual(p_stat2, "verified_foreign_priority")

        # Priority 3: verified PatentsView citation ingestion (mocked HTTP responses)
        class FakeResp:
            def __init__(self, payload):
                self.status_code = 200
                self._payload = payload

            def json(self):
                return self._payload

        def fake_post(url, json=None, headers=None, timeout=30):
            if "patent_id" in (json or {}).get("q", {}):
                return FakeResp({"us_patent_citations": [{"patent_id": "10872291", "citation_patent_id": "9999999", "citation_sequence": 1}]})
            return FakeResp({"us_patent_citations": [{"patent_id": "11200000", "citation_patent_id": "10872291", "citation_sequence": 1}]})

        with patch("requests.post", side_effect=fake_post):
            bwd, fwd, ok = fetch_patentsview_citations(["US10872291"], api_key="test_key")
        self.assertTrue(ok)
        self.assertEqual(bwd.get("US10872291"), ["US9999999"])
        self.assertEqual(fwd.get("US10872291"), ["US11200000"])

        # Priority 4: claim-match confidence calibration & threshold evaluation
        tmpl_path = os.path.join(PROJECT_ROOT, "data", "claim_match_eval_template.json")
        with open(tmpl_path, "r", encoding="utf-8") as f:
            examples = json.load(f)["examples"]

        th_eval = evaluate_claim_thresholds(examples)
        self.assertGreaterEqual(th_eval["accuracy"], 0.8)

        cal = ClaimConfidenceCalibrator()
        uncal = cal.predict_confidence(0.80, 0.60)
        self.assertFalse(uncal["is_calibrated"])
        self.assertIsNone(uncal["calibrated_confidence"])

        cal_metrics = cal.fit(examples)
        self.assertTrue(cal.is_fitted)
        self.assertLess(cal_metrics["brier_score"], 0.25)
        pred_hi = cal.predict_confidence(0.85, 0.72)
        pred_lo = cal.predict_confidence(0.20, 0.05)
        self.assertTrue(pred_hi["is_calibrated"])
        self.assertGreater(pred_hi["calibrated_confidence"], pred_lo["calibrated_confidence"])

        # Verify calibrated explanations & section-aware refined query integration
        q_refined = refine_query_for_benchmark("smart hydration bottle sensor", self.engine)
        res_sec_ref, _ = self.engine.search(
            q_refined,
            top_k=2,
            mode="hybrid_weighted",
            retrieval_scope="section_aware",
            section_queries={"title": "Smart Hydration Bottle", "abstract": q_refined, "description": q_refined, "claims": q_refined},
        )
        elems = extract_invention_elements(
            title="Smart Hydration Bottle",
            abstract="A connected drinking bottle measures fluid volume with sensors and sends mobile alerts.",
        )
        exps_cal = build_patent_explanations(
            q_refined, elems, res_sec_ref, self.engine.model, retrieval_scope="section_aware", calibrator=cal
        )
        self.assertGreater(len(exps_cal), 0)
        self.assertTrue(all(m["is_calibrated"] for m in exps_cal[0]["claim_mappings"]))


class TestNextFivePriorities(unittest.TestCase):
    def test_priority1_real_qrels_kappa_and_graded_ndcg(self):
        tmp_dir = tempfile.mkdtemp()
        qrels_path = os.path.join(tmp_dir, "human_qrels.json")
        queries_path = os.path.join(tmp_dir, "real_q.json")
        corpus_path = os.path.join(tmp_dir, "auth_corpus.csv")

        pd.DataFrame([
            {"patent_id": "CCDV-REAL-0001", "title": "Fuel Cell", "abstract": "Cathode gas conditioning.", "is_synthetic": False},
            {"patent_id": "CCDV-REAL-0002", "title": "Wind Engine", "abstract": "Piston panel wind turbine.", "is_synthetic": False},
        ]).to_csv(corpus_path, index=False)

        with open(queries_path, "w", encoding="utf-8") as f:
            json.dump([{"query_id": "RQ1", "split": "test", "query": "fuel cell cathode"}], f)

        save_human_qrel_judgment("RQ1", "CCDV-REAL-0001", 3, "curated_baseline_annotator", "curated", "curated_pending_independent_review", qrels_path=qrels_path)
        audit_curated = verify_human_qrels_integrity(qrels_path, corpus_path)
        self.assertEqual(audit_curated["benchmark_grade_status"], "CURATED_REAL_CORPUS_PENDING_INDEPENDENT_REVIEW")
        self.assertEqual(audit_curated["human_reviewed_count"], 0)

        save_human_qrel_judgment("RQ1", "CCDV-REAL-0001", 3, "rev_1", "exact", "human_reviewed", qrels_path=qrels_path)
        save_human_qrel_judgment("RQ1", "CCDV-REAL-0002", 0, "rev_1", "unrelated", "human_reviewed", qrels_path=qrels_path)
        audit_single = verify_human_qrels_integrity(qrels_path, corpus_path)
        self.assertEqual(audit_single["benchmark_grade_status"], "PARTIALLY_HUMAN_REVIEWED_SINGLE_ANNOTATOR")

        save_human_qrel_judgment("RQ1", "CCDV-REAL-0001", 3, "rev_2", "exact", "human_reviewed", qrels_path=qrels_path)
        save_human_qrel_judgment("RQ1", "CCDV-REAL-0002", 0, "rev_2", "unrelated", "human_reviewed", qrels_path=qrels_path)

        audit = verify_human_qrels_integrity(qrels_path, corpus_path)
        self.assertEqual(audit["benchmark_grade_status"], "VERIFIED_INDEPENDENT_DUAL_HUMAN_REVIEWED")
        self.assertEqual(audit["invalid_synthetic_count"], 0)
        kap = compute_inter_annotator_kappa(qrels_path)
        self.assertEqual(kap["kappa"], 1.0)

        merged = merge_real_queries_with_qrels(queries_path, qrels_path, min_relevant_grade=2)
        self.assertEqual(merged[0]["relevant_ids"], ["CCDV-REAL-0001"])
        self.assertAlmostEqual(compute_graded_ndcg_at_k(["CCDV-REAL-0001", "CCDV-REAL-0002"], merged[0]["graded_relevance"], k=2), 1.0)

    def test_priority2_claim_mapping_validation_dataset(self):
        val_path = os.path.join(PROJECT_ROOT, "data", "claim_mapping_validation_dataset.json")
        if os.path.exists(val_path):
            eng = TestHybridSearchEngineAndPipeline.engine
            res = evaluate_claim_mapping_pipeline(val_path, eng.model)
            self.assertEqual(res["n_examples"], 120)
            self.assertGreaterEqual(res["accuracy"], 0.85)
            self.assertGreaterEqual(res["macro_f1"], 0.85)
            self.assertGreaterEqual(res["per_class"]["Partial"]["recall"], 0.80)
            self.assertEqual(res["cv_calibration"]["cv_type"], "GroupKFold_by_element_text")
            self.assertEqual(len(res["confusion_matrix"]["matrix"]), 3)
            self.assertGreaterEqual(res["cv_calibration"]["oof_calibrator_accuracy"], 0.90)

            alt = evaluate_alternative_thresholds(val_path, eng.model)
            self.assertEqual(alt["split_audit"]["shared_element_leakage"], 0)
            exact_ov, tech_ov, _ = compute_technical_element_overlap("silicon nanowires filtering", "silicon nanowire filter")
            self.assertGreaterEqual(tech_ov, exact_ov)

    def test_priority4_cross_encoder_selection_and_caching(self):
        df_rank = pd.DataFrame([
            {"patent_id": "P1", "text": "short doc", "hybrid_score": 0.95},
            {"patent_id": "P2", "text": "medium length document text", "hybrid_score": 0.88},
            {"patent_id": "P3", "text": "another relevant patent text", "hybrid_score": 0.80},
            {"patent_id": "P4", "text": "very weak tail document", "hybrid_score": 0.20},
            {"patent_id": "P5", "text": "another tail document", "hybrid_score": 0.10},
        ])
        m_fixed = HybridPatentSearch._select_rerank_candidates(df_rank, top_k=2, top_candidates_for_rerank=5, rerank_strategy="fixed_top_k")
        m_adapt = HybridPatentSearch._select_rerank_candidates(
            df_rank, top_k=2, top_candidates_for_rerank=5, rerank_strategy="adaptive_margin", rerank_min_candidates=2, rerank_score_margin=0.25
        )
        self.assertEqual(m_fixed, 5)
        self.assertEqual(m_adapt, 3)

        class MockCE:
            max_length = 128
            tokenizer = None

            def __init__(self):
                self.calls = 0

            def predict(self, pairs, batch_size=32, show_progress_bar=False):
                self.calls += 1
                return [0.9 - 0.1 * i for i in range(len(pairs))]

        eng = TestHybridSearchEngineAndPipeline.engine
        prev_ce = eng._cross_encoder
        try:
            mock_ce = MockCE()
            eng._cross_encoder = mock_ce
            eng._ce_pair_cache.clear()
            s1, hits1 = eng._score_cross_encoder_batched("battery separator", df_rank.head(3), batch_size=32, max_length_override=256, use_cache=True)
            s2, hits2 = eng._score_cross_encoder_batched("battery separator", df_rank.head(3), batch_size=32, max_length_override=256, use_cache=True)
            self.assertEqual(hits1, 0)
            self.assertEqual(hits2, 3)
            self.assertEqual(mock_ce.calls, 1)
            self.assertTrue(np.allclose(s1, s2))
        finally:
            eng._cross_encoder = prev_ce

    def test_priority5_reproducibility_and_bootstrap_ci(self):
        set_global_seed(42)
        ci = compute_bootstrap_ci([0.7, 0.8, 0.9, 0.75, 0.85], n_bootstrap=200, seed=42)
        self.assertLessEqual(ci["ci_low"], ci["mean"])
        self.assertGreaterEqual(ci["ci_high"], ci["mean"])

        dci = compute_paired_bootstrap_ci([0.85, 0.90, 0.88, 0.92], [0.70, 0.72, 0.71, 0.74], n_bootstrap=200, seed=42)
        self.assertGreater(dci["ci_low"], 0.1)

        cfg_path = os.path.join(PROJECT_ROOT, "configs", "experiment_default.json")
        if os.path.exists(cfg_path):
            cfg = load_experiment_config(cfg_path)
            self.assertEqual(cfg["seed"], 42)
            self.assertEqual(len(compute_file_sha256(cfg_path)), 64)

        tmp_manifest = os.path.join(tempfile.mkdtemp(), "run_manifest.json")
        out_p = write_run_manifest("test_run", {"seed": 42}, {}, [], {"ok": True}, tmp_manifest)
        self.assertTrue(os.path.exists(out_p))


class TestResearchValidationPhase(unittest.TestCase):
    def test_validation_task1_blind_pack_import_and_adjudication(self):
        tmp_dir = tempfile.mkdtemp()
        corpus_csv = os.path.join(tmp_dir, "auth.csv")
        queries_json = os.path.join(tmp_dir, "rq.json")
        pack1 = os.path.join(tmp_dir, "pack1.csv")
        pack2 = os.path.join(tmp_dir, "pack2.csv")
        qrels_json = os.path.join(tmp_dir, "qrels.json")
        adj_json = os.path.join(tmp_dir, "adj.json")

        pd.DataFrame([
            {"patent_id": "CCDV-REAL-0001", "title": "Fuel Cell", "abstract": "Cathode barrier film for fuel cell.", "is_synthetic": False},
            {"patent_id": "CCDV-REAL-0002", "title": "Wind Piston", "abstract": "Reciprocating wind panel engine.", "is_synthetic": False},
        ]).to_csv(corpus_csv, index=False)
        with open(queries_json, "w", encoding="utf-8") as f:
            json.dump([{"query_id": "RQ1", "domain": "CleanTech", "query": "fuel cell cathode"}], f)

        exp = export_blind_annotation_pack(
            csv_path=corpus_csv,
            queries_path=queries_json,
            out_csv_paths=[pack1, pack2],
            pool_per_retriever=2,
            max_candidates_per_query=2,
        )
        self.assertEqual(exp["total_blinded_pairs"], 2)
        self.assertTrue(verify_identical_blind_packs(pack1, pack2)["identical"])

        df1 = pd.read_csv(pack1, dtype=str, keep_default_na=False)
        df2 = pd.read_csv(pack2, dtype=str, keep_default_na=False)
        for df_p, rev in ((df1, "examiner_A"), (df2, "examiner_B")):
            df_p["reviewer_id"] = rev
            df_p["relevance_grade_0_to_3"] = df_p["patent_id"].map(lambda p: "3" if p == "CCDV-REAL-0001" else "0")
            df_p["rationale"] = "Reviewed abstract."

        # Introduce one disagreement on CCDV-REAL-0002 for reviewer B
        df2.loc[df2["patent_id"] == "CCDV-REAL-0002", "relevance_grade_0_to_3"] = "1"
        df1.to_csv(pack1, index=False)
        df2.to_csv(pack2, index=False)

        r1 = import_reviewer_csv(pack1, qrels_path=qrels_json)
        r2 = import_reviewer_csv(pack2, qrels_path=qrels_json)
        self.assertEqual(r1["imported_judgments"], 2)
        self.assertEqual(r2["imported_judgments"], 2)

        adj = adjudicate_dual_reviewers("examiner_A", "examiner_B", qrels_path=qrels_json, corpus_csv=corpus_csv, report_out_path=adj_json)
        self.assertEqual(adj["shared_pairs"], 2)
        self.assertEqual(adj["disagreement_count"], 1)
        self.assertEqual(adj["qrels_integrity"]["benchmark_grade_status"], "VERIFIED_INDEPENDENT_DUAL_HUMAN_REVIEWED")

        res_adj = resolve_adjudicated_judgments(
            [{"query_id": "RQ1", "patent_id": "CCDV-REAL-0002", "final_grade": 0, "adjudication_rationale": "Consensus 0"}],
            qrels_path=qrels_json,
        )
        self.assertEqual(res_adj["adjudicated_pairs_saved"], 1)

    def test_validation_task2_isolated_authentic_blocks_synthetic(self):
        tmp_dir = tempfile.mkdtemp()
        syn_csv = os.path.join(tmp_dir, "syn.csv")
        q_json = os.path.join(tmp_dir, "q.json")
        qrels_json = os.path.join(tmp_dir, "qrels.json")
        pd.DataFrame([{"patent_id": "SYN1", "title": "A", "abstract": "B", "is_synthetic": True}]).to_csv(syn_csv, index=False)
        with open(q_json, "w", encoding="utf-8") as f:
            json.dump([{"query_id": "Q1", "split": "test", "query": "A"}], f)
        save_human_qrel_judgment("Q1", "SYN1", 3, "rev_1", "ok", "human_reviewed", qrels_path=qrels_json)
        with self.assertRaises(ValueError):
            run_isolated_authentic_experiments(csv_path=syn_csv, queries_path=q_json, qrels_path=qrels_json, out_dir=tmp_dir)

    def test_validation_task5_scale_corpus_builder_and_benchmark(self):
        tmp_dir = tempfile.mkdtemp()
        demo_csv = os.path.join(PROJECT_ROOT, "data", "patents_demo.csv")
        demo_len = len(pd.read_csv(demo_csv))
        # By default allow_duplication=False refuses simulating larger collections via duplication
        with self.assertRaises(ValueError):
            build_scaled_corpus_csv(demo_csv, demo_len + 10, os.path.join(tmp_dir, "fail.csv"))

        out_slice = os.path.join(tmp_dir, "unique_5.csv")
        origin = build_scaled_corpus_csv(demo_csv, 5, out_slice, allow_duplication=False)
        self.assertEqual(origin, "unique_authentic_records_5")
        df_s = pd.read_csv(out_slice)
        self.assertEqual(len(df_s), 5)
        self.assertEqual(df_s["patent_id"].nunique(), 5)

        out_bench_csv = os.path.join(tmp_dir, "scale_out.csv")
        res_df = run_scale_benchmark(
            base_csv=demo_csv,
            sizes=[5, 8],
            queries=["connected hydration bottle sensor"],
            out_csv=out_bench_csv,
            include_cross_encoder=False,
        )
        self.assertTrue(os.path.exists(out_bench_csv))
        self.assertEqual(sorted(res_df["Collection_Size"].unique().tolist()), [5, 8])

    def test_validation_strict_annotation_status_and_kappa_guards(self):
        tmp_dir = tempfile.mkdtemp()
        corpus_csv = os.path.join(tmp_dir, "auth.csv")
        qrels_json = os.path.join(tmp_dir, "qrels.json")
        pack1 = os.path.join(tmp_dir, "pack1.csv")
        pack2 = os.path.join(tmp_dir, "pack2.csv")

        pd.DataFrame([
            {"patent_id": "CCDV-REAL-0001", "title": "Fuel Cell", "abstract": "Cathode barrier film.", "is_synthetic": False},
            {"patent_id": "CCDV-REAL-0002", "title": "Wind Engine", "abstract": "Piston panel wind engine.", "is_synthetic": False},
        ]).to_csv(corpus_csv, index=False)

        # Reject invalid grades, reserved IDs, and non-standardized review statuses
        with self.assertRaises(ValueError):
            save_human_qrel_judgment("RQ1", "CCDV-REAL-0001", 1.5, "rev_1", "bad", "human_reviewed", qrels_path=qrels_json)
        with self.assertRaises(ValueError):
            save_human_qrel_judgment("RQ1", "CCDV-REAL-0001", -1, "rev_1", "bad", "human_reviewed", qrels_path=qrels_json)
        with self.assertRaises(ValueError):
            save_human_qrel_judgment("RQ1", "CCDV-REAL-0001", True, "rev_1", "bad", "human_reviewed", qrels_path=qrels_json)
        with self.assertRaises(ValueError):
            save_human_qrel_judgment("RQ1", "CCDV-REAL-0001", 2, "rev_1", "old status", "curated_reviewed", qrels_path=qrels_json)
        with self.assertRaises(ValueError):
            save_human_qrel_judgment("RQ1", "CCDV-REAL-0001", 2, "curated_baseline_annotator", "spoof", "human_reviewed", qrels_path=qrels_json)

        self.assertEqual(validate_reviewer_grade("2"), 2)
        with self.assertRaises(ValueError):
            validate_reviewer_grade("1.5")
        with self.assertRaises(ValueError):
            validate_reviewer_grade("-1")
        with self.assertRaises(ValueError):
            validate_reviewer_id("curated_baseline_annotator")

        # Save curated pending judgment & blank blind CSVs -> kappa must stay None & pending
        save_human_qrel_judgment("RQ1", "CCDV-REAL-0001", 3, "curated_baseline_annotator", "curated", "curated_pending_independent_review", qrels_path=qrels_json)
        pd.DataFrame([{"query_id": "RQ1", "patent_id": "CCDV-REAL-0001", "relevance_grade_0_to_3": "", "reviewer_id": ""}]).to_csv(pack1, index=False)
        pd.DataFrame([{"query_id": "RQ1", "patent_id": "CCDV-REAL-0001", "relevance_grade_0_to_3": "", "reviewer_id": ""}]).to_csv(pack2, index=False)
        dv = validate_independent_double_review(pack1, pack2, qrels_path=qrels_json, corpus_csv=corpus_csv)
        self.assertEqual(dv["double_review_status"], "PENDING_INDEPENDENT_HUMAN_COMPLETION")
        self.assertIsNone(dv["cohens_kappa"])
        self.assertEqual(dv["qrels_integrity"]["benchmark_grade_status"], "CURATED_REAL_CORPUS_PENDING_INDEPENDENT_REVIEW")

        # Overwrite guard preserves existing non-empty blind CSV files
        sentinel_queries = os.path.join(tmp_dir, "rq.json")
        with open(sentinel_queries, "w", encoding="utf-8") as f:
            json.dump([{"query_id": "RQ1", "domain": "CleanTech", "query": "fuel cell"}], f)
        pd.DataFrame([{"query_id": "SENTINEL", "patent_id": "X", "relevance_grade_0_to_3": "3", "reviewer_id": "keep"}]).to_csv(pack1, index=False)
        export_blind_annotation_pack(corpus_csv, sentinel_queries, out_csv_paths=[pack1, pack2], overwrite_existing=False)
        preserved = pd.read_csv(pack1, dtype=str, keep_default_na=False)
        self.assertEqual(preserved.iloc[0]["query_id"], "SENTINEL")

    def test_validation_hupd_5k_provenance_and_metadata_completeness(self):
        hupd_csv = os.path.join(PROJECT_ROOT, "data", "patents_verified_hupd_5k.csv")
        if os.path.exists(hupd_csv):
            audit = validate_patent_dataset(hupd_csv)
            self.assertEqual(audit["total_records"], 5200)
            self.assertEqual(audit["unique_records"], 5200)
            self.assertEqual(audit["unique_publications"], 5198)
            self.assertEqual(audit["unique_applications"], 5200)
            self.assertEqual(audit["unique_verified_families"], 0)
            self.assertEqual(audit["verified_citation_records"], 0)
            self.assertEqual(audit["synthetic_records"], 0)
            for field in ("assignee", "family_id", "priority_date", "cited_patents", "cited_by_patents"):
                self.assertIn(field, audit["unavailable_fields"])

        # Ensure HybridPatentSearch.get_corpus_provenance_summary never confuses derived dedup keys with verified families
        tmp_csv = os.path.join(tempfile.mkdtemp(), "hupd_mini.csv")
        pd.DataFrame([
            {
                "patent_id": "20160000001",
                "publication_number": "20160000001",
                "application_number": "14/100001",
                "title": "Solid State Cell",
                "abstract": "Ceramic oxide separator.",
                "description": "Details of separator.",
                "claims": "1. A cell.",
                "cpc_class": "H01M",
                "ipc_section": "H",
                "filing_date": "2015-01-01",
                "publication_date": "2016-01-01",
                "priority_date": "",
                "assignee": "",
                "family_id": "",
                "family_id_verified": False,
                "citations_verified": False,
                "is_synthetic": False,
                "metadata_verified": True,
                "data_provenance": "hf:HUPD/hupd:sample-jan-2016",
            }
        ]).to_csv(tmp_csv, index=False)
        eng_mini = HybridPatentSearch(csv_path=tmp_csv, enable_cross_encoder=False)
        summ = eng_mini.get_corpus_provenance_summary()
        self.assertEqual(summ["unique_records"], 1)
        self.assertEqual(summ["unique_publications"], 1)
        self.assertEqual(summ["unique_applications"], 1)
        self.assertEqual(summ["unique_verified_families"], 0)
        self.assertEqual(summ["unique_families"], 0)
        self.assertEqual(summ["derived_dedup_keys"], 1)
        self.assertEqual(summ["assignee_populated_pct"], 0.0)

    def test_validation_claim_mapping_provenance_and_external_leakage_guard(self):
        internal_p = os.path.join(PROJECT_ROOT, "data", "claim_mapping_validation_dataset.json")
        ext_tpl = os.path.join(PROJECT_ROOT, "data", "claim_mapping_external_template.json")
        meta = load_claim_validation_metadata(internal_p)
        self.assertEqual(meta["evidence_origin"], "INTERNAL_CURATED_VALIDATION_SET")
        self.assertFalse(meta["independently_human_reviewed"])
        self.assertEqual(meta["review_status"], "curated_pending_independent_review")
        self.assertEqual(meta["n_examples"], 120)

        eng = TestHybridSearchEngineAndPipeline.engine
        ext_pending = evaluate_external_claim_validation(ext_tpl, eng.model, internal_dataset_path=internal_p)
        self.assertEqual(ext_pending["status"], "AWAITING_EXTERNAL_HUMAN_REVIEWED_DATA")
        self.assertEqual(ext_pending["external_examples_count"], 0)
        self.assertFalse(ext_pending["independently_human_reviewed"])

        # Leakage check: overlapping internal element_text must raise ValueError
        tmp_ext = os.path.join(tempfile.mkdtemp(), "ext_leak.json")
        with open(tmp_ext, "w", encoding="utf-8") as f:
            json.dump({
                "examples": [{
                    "pair_id": "EXT1",
                    "element_text": "a silicon nanowire anode coated with a solid ceramic sulfide electrolyte layer",
                    "passage_text": "Novel passage not seen.",
                    "label": "Exact",
                    "reviewer_id": "examiner_1",
                }]
            }, f)
        with self.assertRaises(ValueError):
            evaluate_external_claim_validation(tmp_ext, eng.model, internal_dataset_path=internal_p)

        # Clean disjoint external examples evaluate cleanly
        tmp_ext_ok = os.path.join(tempfile.mkdtemp(), "ext_ok.json")
        with open(tmp_ext_ok, "w", encoding="utf-8") as f:
            json.dump({
                "examples": [
                    {
                        "pair_id": "EXT_OK1",
                        "element_text": "cryogenic superconducting niobium resonator cavity",
                        "passage_text": "A niobium superconducting radio-frequency resonator cavity operated under cryogenic liquid helium cooling.",
                        "label": "Exact",
                        "reviewer_id": "examiner_1",
                    },
                    {
                        "pair_id": "EXT_OK2",
                        "element_text": "cryogenic superconducting niobium resonator cavity",
                        "passage_text": "A rotary hydraulic vane pump for heavy earthmoving excavating machinery.",
                        "label": "Missing",
                        "reviewer_id": "examiner_1",
                    },
                ]
            }, f)
        ext_ok = evaluate_external_claim_validation(tmp_ext_ok, eng.model, internal_dataset_path=internal_p)
        self.assertEqual(ext_ok["status"], "VERIFIED_EXTERNAL_CLAIM_VALIDATION")
        self.assertTrue(ext_ok["independently_human_reviewed"])
        self.assertEqual(ext_ok["internal_overlap_count"], 0)

    def test_validation_qrels_review_status_and_provenance_consistency(self):
        qrels_p = os.path.join(PROJECT_ROOT, "data", "human_qrels_real_benchmark.json")
        ccdv_p = os.path.join(PROJECT_ROOT, "data", "patents_authentic_ccdv.csv")
        r1_p = os.path.join(PROJECT_ROOT, "data", "annotation_blind_pack_reviewer_1.csv")
        r2_p = os.path.join(PROJECT_ROOT, "data", "annotation_blind_pack_reviewer_2.csv")
        with open(qrels_p, "r", encoding="utf-8") as f:
            payload = json.load(f)
        for rec in payload.get("judgments", []):
            self.assertIn(rec.get("review_status"), VALID_REVIEW_STATUSES)
        dv = validate_independent_double_review(r1_p, r2_p, qrels_path=qrels_p, corpus_csv=ccdv_p)
        self.assertTrue(dv["identical_pair_set"])
        self.assertEqual(dv["total_pairs_per_sheet"], 116)
        self.assertIsNone(dv["cohens_kappa"])
        self.assertEqual(dv["qrels_integrity"]["benchmark_grade_status"], "CURATED_REAL_CORPUS_PENDING_INDEPENDENT_REVIEW")


if __name__ == "__main__":
    unittest.main(verbosity=2)
