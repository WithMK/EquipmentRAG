"""Phase 7 control cases. No model downloads, GPUs or network."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from app.agent_context import Budget
from app.cli import main
from app.evaluation import EvaluationError, contains_text
from app.llm.base import LlmResponse, LlmUsage
from app.quality import compare, load_cases
from app.quality_run import run
from examples.phase7.demo import CASES, lab


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.cfg = self.enterContext(lab())
        self.root = self.cfg.project_root
        self.data = self.root / "approved.jsonl"
        self.output = self.root / "quality.json"
        self.examples = [json.loads(s) for s in CASES.read_text(encoding="utf8").splitlines()]

    def write(self, *rows):
        self.data.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf8")
        return self.data

    def execute(self, **options):
        return run(self.cfg, self.data, modes=("lexical",), **options)["profiles"]["lexical"]

    def cli(self, *flags):
        args = ["equipment-rag", "quality", "--config", str(self.root / "config/hybrid.yaml"),
                "--dataset", str(CASES), "--modes", "lexical", *flags]
        with patch.object(sys, "argv", args), redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()):
            try:
                result = main()
            except SystemExit as exc:
                return exc.code, None
        return result, json.loads(out.getvalue())

    def test_offline_cli_and_privacy(self):
        with patch("app.quality_run.create_llm_client") as llm:
            status, printed = self.cli("--warmup", "--require-all", "--min-hit-at-1", "0.9",
                                       "--min-context-recall", "0.9", "--output", str(self.output))
            llm.assert_not_called()
        self.assertEqual(status, 0)
        self.assertNotIn("cases", printed["profiles"]["lexical"])
        raw = self.output.read_text(encoding="utf8")
        for secret in ("PreAlign", "CheckVacuum", "TK-A12", "협력업체", str(self.root)):
            self.assertNotIn(secret, raw)
        profile = json.loads(raw)["profiles"]["lexical"]
        stats = profile["metrics"]
        self.assertEqual((stats["positive_cases"], stats["hold_cases"]), (10, 2))
        self.assertEqual((stats["retrieved"], stats["retained"]), (16, 16))
        self.assertEqual(stats["hold_pass_rate"], 1)
        self.assertEqual(stats["answer_pass_rate"], None)
        self.assertEqual(set(stats["by_domain"]), {"work", "equipment", "code", "reference"})
        self.assertGreater(stats["compression_savings"], 0)
        self.assertEqual(self.cli("--output", str(self.output))[0], 2)
        self.assertEqual(self.output.read_text(encoding="utf8"), raw)

    def test_regression_cannot_hide_behind_top_k(self):
        self.assertEqual(self.cli("--output", str(self.output))[0], 0)
        status, data = self.cli("--max-tokens", "300", "--baseline", str(self.output),
                                "--fail-on-regression", "--min-retention", ".9")
        self.assertEqual(status, 1)
        self.assertIn("lexical:regression", data["failed_gates"])
        self.assertIn("lexical:retention", data["failed_gates"])
        profile = data["profiles"]["lexical"]
        self.assertEqual(profile["metrics"]["recall_at_k"], 1)
        self.assertLess(profile["metrics"]["context_recall"], 1)
        self.assertIn("retained", profile["comparison"]["regressions"]["q05"])
        self.assertEqual(self.cli("--baseline", str(self.output), "--fail-on-regression")[0], 0)
        self.assertEqual(self.cli("--baseline", str(self.output), "--top-k", "2")[0], 2)
        self.assertEqual(self.cli("--fail-on-regression")[0], 2)
        self.write(self.examples[0])
        with self.assertRaisesRegex(EvaluationError, "dataset_sha256"):
            self.execute(baseline=self.output)

    def test_same_document_dropped_phrase_is_a_loss(self):
        self.write(dict(id="drop", query="PreHeating", source_type="document",
                        filters={"document": {"domain": "work"}},
                        expected=[dict(domain="work", contains="별도 회의실")]))
        uncompressed = self.execute(budget=Budget(compression=False))
        compressed = self.execute()
        self.assertEqual(uncompressed["metrics"]["compression_savings"], 0)
        self.assertEqual(compressed["cases"][0]["selected"], 1)
        self.assertEqual(compressed["cases"][0]["lost"], [1])
        self.assertEqual(compressed["metrics"]["retention"], 0)
        self.assertEqual(compressed["cases"][0]["loss_reasons"], {"1": "compression"})
        diff = compare(compressed["cases"], uncompressed["cases"])
        self.assertIn("retained", diff["improvements"]["drop"])

    def test_diagnostic_stages_and_limits(self):
        self.write(self.examples[1])
        for budget, stage in ((Budget(max_chars=1), "character_limit"),
                              (Budget(max_sources=1), "source_limit"), (Budget(max_tokens=1), "token_limit")):
            profile = self.execute(budget=budget)
            self.assertEqual(profile["metrics"]["diagnostics"][stage], 1)
            self.assertIn(stage, profile["cases"][0]["loss_reasons"].values())
        status, data = self.cli("--max-tokens", "300", "--details", "--require-all")
        self.assertEqual(status, 1)
        self.assertEqual(data["profiles"]["lexical"]["metrics"]["diagnostics"]["token_limit"], 5)

    def test_overlapping_outputs_never_write_a_private_report_to_the_share_path(self):
        status, _ = self.cli("--output", str(self.output), "--share-output", str(self.output))
        self.assertEqual(status, 2)
        self.assertFalse(self.output.exists())

    def test_share_output_excludes_identifiers_and_free_text(self):
        self.write(dict(id="SECRET_CASE_123", query="E-7310", expected=[{"domain": "code"}]))
        status, printed = self.cli("--dataset", str(self.data), "--share-output", str(self.output), "--require-all")
        self.assertEqual(status, 1)
        raw = self.output.read_text(encoding="utf8")
        self.assertEqual(printed, json.loads(raw))
        for key in ("SECRET_CASE_123", "E-7310", "sha256", "generation", "failed_ids", str(self.root), "search"):
            self.assertNotIn(key, raw)
        summary = printed["profiles"]["lexical"]
        self.assertEqual(summary["failed"], 1)
        self.assertEqual(summary["diagnostics"]["no_candidates"], 1)
        self.assertEqual(self.cli("--share-output", str(self.output))[0], 2)
        self.assertEqual(self.output.read_text(encoding="utf8"), raw)

    def test_table_and_slow_run_gate(self):
        with patch.object(sys, "argv", ["equipment-rag", "quality", "--config",
                                        str(self.root / "config/hybrid.yaml"), "--dataset", str(CASES),
                                        "--modes", "lexical", "--table", "--max-p95-ms", "0.001"]), \
                redirect_stdout(StringIO()) as out, patch("app.quality_run.perf_counter",
                                                          side_effect=range(24)):
            self.assertEqual(main(), 1)
        self.assertIn("| lexical |", out.getvalue())
        self.assertIn("lexical:p95_context_ms", out.getvalue())

    def test_no_candidates_or_only_negative_cases(self):
        self.write(self.examples[8])
        metrics = self.execute()["metrics"]
        self.assertEqual(metrics["hold_pass_rate"], 1)
        for name in ("hit_at_k", "retention", "context_recall", "total_token_savings", "compression_savings"):
            self.assertIsNone(metrics[name])
        self.write(dict(id="no", query="E-7310", expected=[{"domain": "code"}]))
        row = self.execute()["cases"][0]
        self.assertIn("retrieval_miss", row["reasons"])
        self.assertIn("unexpected_status", row["reasons"])

    def test_no_cross_source_matching_and_forbidden_even_when_not_selected(self):
        self.write(dict(id="mix", query="PreHeating 삭제", expected=[dict(domain="equipment", contains="히팅 통합")],
                        forbidden=[dict(domain="equipment")]))
        row = self.execute(budget=Budget(max_sources=1))["cases"][0]
        self.assertEqual(row["missing"], [1])
        self.assertEqual(row["forbidden"], [1])
        self.assertEqual(row["selected"], 1)
        self.assertIn("forbidden_source", row["reasons"])
        self.assertEqual(set(row["diagnostics"]), {"target_absent", "forbidden_source"})

    def test_invalid_dataset_or_flags(self):
        for changes in ({"status": "PASS"}, {"expected": []}, {"status": "NO_EVIDENCE"},
                        {"expected": [{"domain": "unknown"}]}, {"warnings": ["never"]},
                        {"answer_contains": "not an array"}, {"forbidden": [{}]}):
            with self.subTest(changes=changes), self.assertRaises(EvaluationError):
                load_cases(self.write({**self.examples[0], **changes}))
        for flags in (("--min-context-recall", "nan"), ("--max-p95-ms", "-1"), ("--max-tokens", "0"),
                      ("--answer-tokens", "20"), ("--answers", "--answer-tokens", "0"),
                      ("--min-answer-pass-rate", ".6"), ("--reader-env", "MY_KEY"), ("--top-k", "101")):
            self.assertEqual(self.cli(*flags)[0], 2)
        with self.assertRaisesRegex(EvaluationError, "reranker"):
            run(self.cfg, CASES, modes=("reranked",))

    def test_answer_checks_ground_truth_citations_and_reported_usage(self):
        self.write(self.examples[9], self.examples[8], self.examples[3], self.examples[6])
        client = Mock()
        client.chat.return_value = LlmResponse("CheckVacuum() [S1]", "demo", "stop", LlmUsage(100, 5, 105))
        with patch("app.quality_run.create_llm_client", return_value=client):
            result = self.execute(answers=True)
        client.chat.assert_called_once()
        self.assertEqual(client.chat.call_args.kwargs["max_tokens"], 512)
        self.assertEqual(result["metrics"]["answer_cases"], 1)
        self.assertEqual(result["metrics"]["answer_pass_rate"], 1, result)
        self.assertEqual(result["cases"][0]["answer"]["usage"]["prompt_tokens"], 100)
        self.assertNotIn("CheckVacuum", json.dumps(result))
        self.assertNotIn("answer_contains", client.chat.call_args.args[0][1].content)
        client.chat.return_value = LlmResponse("Sensor [S9]", "demo", "stop")
        with patch("app.quality_run.create_llm_client", return_value=client):
            rejected = self.execute(answers=True, answer_tokens=2048)["cases"][0]["answer"]
        self.assertEqual(client.chat.call_args.kwargs["max_tokens"], 2048)
        self.assertFalse(rejected["passed"])
        self.assertIn("INVALID_CITATION", rejected["issues"])
        self.assertIn("missing_phrase", rejected["issues"])

    def test_managed_output_is_capped_and_recorded_for_comparison(self):
        from dataclasses import replace
        from app.llm.llama_client import TokenBudgetExceeded

        self.write(self.examples[9])
        managed = replace(self.cfg, llm=replace(self.cfg.llm, provider="llama_cpp", context_tokens=32768))
        with patch("app.quality_run.create_llm_client") as factory:
            factory.return_value.chat.side_effect = TokenBudgetExceeded("too long")
            report = run(managed, self.data, modes=("lexical",), answers=True, answer_tokens=8000)
            self.assertEqual(report["answer_tokens"], 4096)
            self.assertEqual(factory.return_value.chat.call_args.kwargs["max_tokens"], 4096)
            row = report["profiles"]["lexical"]["cases"][0]
            self.assertEqual(row["answer"]["issues"], ["token_budget_exceeded"])
            self.output.write_text(json.dumps(report), encoding="utf8")
            with self.assertRaisesRegex(EvaluationError, "answer_tokens"):
                run(managed, self.data, modes=("lexical",), answers=True, answer_tokens=2048, baseline=self.output)

    def test_numeric_and_alarm_boundaries(self):
        self.assertTrue(contains_text("Table로 1개씩\n이송", "1개씩 이송"))
        self.assertFalse(contains_text("Table로 11개씩 이송", "1개씩 이송"))
        self.assertFalse(contains_text("E-7310", "E-731"))
        self.assertFalse(contains_text("0.3 Nm", "3 Nm"))
        self.assertFalse(contains_text("3.5", "3"))
        self.assertFalse(contains_text("TK-A12-P", "TK-A12"))
