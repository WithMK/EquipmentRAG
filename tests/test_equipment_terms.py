"""Offline R3 acceptance tests, including the unchanged R0 dataset."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from app.cli import build_parser
from app.config import ConfigError, load_config
from app.evaluation import evaluate_retrieval, search_settings
from app.rag_service import RagSource, _rrf_fuse, _select_sources
from app.retrieval.terms import alarms, exact_hit, exact_terms, expand_aliases, fts_terms, words
from examples.r0.fts_baseline import run

LAB = Path(__file__).resolve().parents[1] / "examples/r0"
CONFIG = LAB / "config/hybrid.yaml"


class TermTests(unittest.TestCase):
    def test_identifier_boundaries_with_korean_and_prefix_collisions(self):
        self.assertEqual(exact_terms("E-024는 CheckVacuum에서 발생"), ("E-024", "CheckVacuum"))
        self.assertEqual(exact_terms("Loader.WaitForHome()은"), ("WaitForHome",))
        self.assertEqual(exact_terms("checkVacuum과 ALM_204의 조건"), ("ALM_204", "checkVacuum"))
        self.assertTrue(exact_hit(("CheckVacuum",), "loader.CheckVacuum()"))
        self.assertFalse(exact_hit(("CheckVacuum",), "ReCheckVacuum CheckVacuumSlow"))
        self.assertTrue(exact_hit(("E-024",), "알람 E024는"))
        self.assertFalse(exact_hit(("E-024",), "E-0240 / E-024A / PRE-E-024"))
        self.assertEqual(alarms("W102는 w-102 또는 ALM_204"), {"W102", "ALM204"})
        self.assertEqual(fts_terms("E-024는 어떤 조건에서 발생해?"), ["e024"])
        self.assertLessEqual(len(fts_terms(" ".join(f"word{k}" for k in range(200)))), 96)
        self.assertLessEqual(len(exact_terms(" ".join(f"E-{k}" for k in range(200)))), 8)

    def test_korean_particles_and_literal_queries(self):
        self.assertTrue({"원점", "진공", "신호", "바코드"} <= words("원점으로 진공이 신호를 바코드가"))
        self.assertIn("진공", fts_terms("진공이 잡히지 않을 때"))
        self.assertIn("원점", fts_terms("원점에서는"))
        self.assertNotIn("진", fts_terms("진이"))
        for term in fts_terms('VAC" OR * (진공이)'):
            self.assertTrue(term.replace("_", "").isalnum())

    def test_local_alias_configuration_and_summary(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = tmp / "site.yaml"
        config = CONFIG.read_text(encoding="utf-8")
        def read(table):
            path.write_text(config.replace("search:", f"search:\n  term_aliases: {table}"), encoding="utf-8")
            return load_config(path)

        site = read("{VTAG: [진공], 진공: [vacuum]}")
        self.assertEqual(expand_aliases("vTag의 조건", site.search.term_aliases), "vTag의 조건 진공")
        self.assertEqual(expand_aliases("VTAGX", site.search.term_aliases), "VTAGX")
        for summary in (search_settings(site), site.safe_summary()):
            self.assertNotIn("vtag", json.dumps(summary).lower())
        for invalid in ("[]", "{VAC: 진공}", "{E024: [진공]}", "{VAC: [E-024]}",
                        "{VAC: [진공], vac: [흡착]}", "{VAC: []}"):
            with self.subTest(invalid=invalid), self.assertRaises(ConfigError):
                read(invalid)

    def test_unchanged_fts_corpus_meets_r3_targets(self):
        original, current = run()[5], run(equipment_terms=True)[5]
        self.assertEqual(original["dataset_sha256"], current["dataset_sha256"])
        self.assertEqual(current["mixed_case_count"], 8)
        self.assertGreaterEqual(current["hit_rate"], .95)
        self.assertGreaterEqual(current["recall_at_k"], .90)
        self.assertGreaterEqual(current["mixed_complete_rate"], .90)
        self.assertTrue(set(current["missed_ids"]) <= set(original["missed_ids"]))


class RankingTests(unittest.TestCase):
    source = RagSource("", "shared", .7, "a", "a", "a", "", "", 0, 0, "E-024")

    def test_collection_local_rank_and_id(self):
        doc = replace(self.source, source_type="document")
        code2 = replace(self.source, record_id="second")
        result = _rrf_fuse((), (), (self.source, self.source, code2, doc),
                           semantic_weight=.7, lexical_weight=.3, rrf_k=10)
        self.assertEqual([s.source_type for s in result], ["code", "document", "code"])
        self.assertEqual(result[0].score, result[1].score)
        self.assertAlmostEqual(result[2].score, .3 / 12)

    def test_selection_keeps_supported_second_type_and_relabels(self):
        wrong = replace(self.source, code="E-0240", record_id="almost")
        code2 = replace(self.source, record_id="second")
        doc = replace(self.source, source_type="document", record_id="doc")
        items = [wrong, self.source, code2, doc]
        result = _select_sources("E-024는?", items, 2, mixed=True)
        self.assertEqual([s.source_id for s in result], ["C1", "D1"])
        self.assertEqual([s.record_id for s in result], ["shared", "doc"])
        self.assertEqual(_select_sources("E-024", items, 1, mixed=True)[0].record_id, "shared")
        self.assertEqual([s.source_id for s in _select_sources("plain", items, 2, mixed=True)],
                         ["C1", "C2"])
        relevant = replace(doc, lexical_score=1.0)
        self.assertEqual(_select_sources("plain", [*items[:3], relevant], 2, mixed=True)[1].source_id, "D1")

    def test_balancing_does_not_replace_the_only_match_for_an_alarm(self):
        items = [self.source, replace(self.source, record_id="more"),
                 replace(self.source, record_id="b", code="E-025"),
                 replace(self.source, source_type="document")]
        result = _select_sources("E-024와 E-025", items, 2, mixed=True)
        self.assertEqual([s.code for s in result], ["E-024", "E-025"])

    def test_mixed_threshold_requires_both_expected_types(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = tmp / "cases.jsonl"
        config = load_config(CONFIG)
        case = {"id": "x", "query": "test", "source_type": "all",
                "expected": [{"source_type": "code"}]}
        args = build_parser().parse_args(["evaluate", "--config", str(CONFIG), "--dataset", str(path),
                                          "--min-mixed-complete-rate", ".90", "--summary-only"])
        for expected, matches, status in ((["code"], ["code"], 1),
                                          (["code", "document"], ["code"], 1),
                                          (["code", "document"], ["code", "document"], 0)):
            case["expected"] = [{"source_type": kind} for kind in expected]
            path.write_text(json.dumps(case), encoding="utf-8")
            with patch("app.evaluation.RagService") as service, patch("builtins.print"):
                service.return_value.retrieve.return_value = tuple(
                    replace(self.source, source_type=kind) for kind in matches
                )
                report = evaluate_retrieval(config, path)
                self.assertEqual(report.mixed_case_count, len(expected) - 1)
                self.assertEqual(args.handler(args), status)
