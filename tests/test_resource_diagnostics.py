"""Launcher diagnostics use real temporary Chroma/FTS, with deterministic offline models."""
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from app.embedding.embedding_service import LocalEmbeddingService
from app.llm.base import LlmResponse, LlmUsage
from app.llm.llama_client import TokenBudgetExceeded
from app.operations import ApiRequestError
from app.retrieval.reranker import LocalCrossEncoderReranker
from deploy import diagnostics, launcher
from deploy.management import Management


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.yaml = self.root / "config/runtime.yaml"
        self.yaml.parent.mkdir()
        shutil.copyfile(launcher.SOURCE / "config/qwen27b-32k.example.yaml", self.yaml)
        (self.root / "documents").mkdir()
        launcher.configure(self.root)
        cfg = launcher.CFG
        self.cfg = replace(cfg,
            embedding=replace(cfg.embedding, device="cpu", precision="auto", vram_limit_mib=None, cpu_fallback=False),
            search=replace(cfg.search, reranker="nano", reranker_device="cpu",
                           reranker_model_path=self.root / "models/KURE-Reranker-nano"))
        self.cfg.embedding.model_path.mkdir(parents=True)
        self.cfg.search.reranker_model_path.mkdir()
        self.encode = Mock(return_value=SimpleNamespace(
            get_embedding_dimension=lambda: 3, encode=lambda texts, **kwargs: [[1., 0., 0.] for _ in texts]))
        self.cross = Mock(return_value=SimpleNamespace(predict=lambda pairs, **kwargs: [1.] * len(pairs)))
        # Restore this entry alone. A full sys.modules rollback unloads NumPy imports
        # made by Chroma during the first test; its native extension cannot reload on Windows.
        if "sentence_transformers" in sys.modules:
            self.addCleanup(sys.modules.__setitem__, "sentence_transformers", sys.modules["sentence_transformers"])
        else:
            self.addCleanup(sys.modules.pop, "sentence_transformers", None)
        sys.modules["sentence_transformers"] = SimpleNamespace(SentenceTransformer=self.encode,
                                                              CrossEncoder=self.cross)
        self.enterContext(patch.object(diagnostics, "detect_gpu", return_value=None))
        self.encoder = LocalEmbeddingService.shared(self.cfg.embedding)
        self.ranker = LocalCrossEncoderReranker.shared(self.cfg)

    def test_real_disposable_index_repeat_uses_shared_models_and_no_production_paths(self):
        before = self.yaml.read_bytes()
        self.cfg.chromadb.path.mkdir(parents=True)
        sentinel = self.cfg.chromadb.path / "chroma.sqlite3"
        sentinel.write_bytes(b"never open this collection")
        updates = []
        self.encoder.load()
        with patch("app.quality_run.create_llm_client") as llm, patch.object(diagnostics, "server_info") as probe, \
                patch.object(diagnostics, "detect_gpu", return_value={"total": 12000, "free": 7500}):
            summary, profiles = diagnostics.diagnose(self.cfg, 3, False, lambda i, n: updates.append((i, n)))
        self.assertEqual(summary["memory"]["sampled_peak_used_mib"], 4500)
        llm.assert_not_called()
        probe.assert_not_called()
        self.assertEqual(summary["answer"]["status"], "off")
        self.assertEqual(updates, [(i, 75) for i in range(76)])
        self.assertEqual(len(summary["memory"]["rounds"]), 3)
        self.assertEqual(summary["models"]["embedding"]["new_loads"], 0)
        self.assertEqual(summary["models"]["reranker"]["new_loads"], 1)
        self.encode.assert_called_once()
        self.cross.assert_called_once()
        for mode in diagnostics.MODES:
            self.assertEqual(len(profiles[mode]["cases"]), 36)
            self.assertEqual(summary["profiles"][mode]["cases"], 36)
            self.assertEqual(summary["stages"][mode]["embedding_calls"], 36)
        self.assertEqual(summary["stages"]["hybrid"]["reranker_calls"], 0)
        self.assertGreater(summary["stages"]["reranked"]["reranker_calls"], 0)
        self.assertEqual(sentinel.read_bytes(), b"never open this collection")
        self.assertFalse(self.cfg.search.lexical_path.exists())
        self.assertEqual(self.yaml.read_bytes(), before)
        for private in ("AX12", "TK-A12", "i01", str(self.root), self.cfg.llm.model):
            self.assertNotIn(private, json.dumps(summary))

    def test_optional_answer_only_uses_one_synthetic_prompt_and_verifies_citations(self):
        def chat(messages, **options):
            data = json.loads(messages[-1].content)
            self.assertEqual(data["question"], "AX12 모터 형번")
            source = data["sources"][0]["source_id"]
            return LlmResponse("TK-A12 [" + source + "]", "private-name", "stop", LlmUsage(201, 9, 210))

        client = Mock()
        client.chat.side_effect = chat
        with patch.object(diagnostics, "server_info", return_value={"models": [self.cfg.llm.model]}), \
                patch("app.quality_run.create_llm_client", return_value=client) as factory:
            summary, _ = diagnostics.diagnose(self.cfg, 1, True, lambda *_: None)
        factory.assert_called_once_with(self.cfg.llm)
        client.chat.assert_called_once()
        self.assertEqual(client.chat.call_args.kwargs["max_tokens"], 512)
        answer = summary["answer"]
        self.assertEqual(answer["status"], "passed")
        self.assertEqual((answer["prompt_tokens"], answer["completion_tokens"]), (201, 9))
        self.assertGreater(answer["evidence_tokens"], 0)
        self.assertGreaterEqual(answer["llm_ms"], 0)
        for private in ("private-name", "AX12", "TK-A12"):
            self.assertNotIn(private, json.dumps(summary))

    def test_invalid_answer_missing_citation_and_token_exhaustion_do_not_pass(self):
        client = Mock()
        with diagnostics.trial(self.cfg, identifiers=True) as lab, \
                patch.object(diagnostics, "server_info", return_value={"models": [self.cfg.llm.model]}), \
                patch("app.quality_run.create_llm_client", return_value=client):
            cfg = replace(lab, llm=self.cfg.llm)
            for text in ("TK-A12-P [D1]", "TK-A12"):
                client.chat.return_value = LlmResponse(text, "private-name", "stop")
                answer = diagnostics._answer(cfg)
                self.assertEqual(answer["status"], "failed")
                self.assertIsNone(answer["prompt_tokens"])
            client.chat.side_effect = TokenBudgetExceeded("test slot")
            self.assertEqual(diagnostics._answer(cfg)["status"], "budget")

    def test_missing_llm_or_wrong_alias_will_not_send_prompt(self):
        with patch.object(diagnostics, "server_info", return_value={"models": ["other"]}), \
                patch("app.quality_run.create_llm_client") as factory:
            self.assertEqual(diagnostics._answer(self.cfg), {"status": "unavailable"})
        factory.assert_not_called()

    def test_validate_options_stop_and_serialization_before_model_loading(self):
        manager = Management(launcher, None)
        for rounds, with_llm in [(True, False), (0, False), (2, True), (1, "yes"), (5, 0)]:
            with self.assertRaises(ValueError):
                manager._diagnose(rounds, with_llm)
        with self.assertRaises(ApiRequestError):
            manager.request("diagnose", dict(rounds=1, with_llm=False, url="unexpected"))
        (launcher.STATE / "stop.request").touch()
        manager.request("diagnose", dict(rounds=1, with_llm=False))
        with self.assertRaises(ApiRequestError):
            manager.request("scan", {})
        manager.process()
        self.assertIn("중단", manager.last_job["error"])
        self.assertIsNone(manager.quality)
        self.assertFalse((launcher.STATE / "diagnostics.json").exists())
        self.encode.assert_not_called()
        self.cross.assert_not_called()

    def test_history_is_bounded_and_filters_private_fields(self):
        summary = dict(format="equipment-diagnostics-v1", ranker="nano", rounds=1, warnings=[],
                       profiles={"reranked": dict(hit_at_1=.5, context_recall=.7, p95_context_ms=85, cases=12, failed=1)})
        path = self.root / "diagnostics.json"
        path.write_bytes(b"broken")
        diagnostics.remember(self.root, summary)
        self.assertNotIn("previous", summary)
        old = json.loads(path.read_bytes())
        path.write_text(json.dumps({**old, "secret": "private text"}))
        new = dict(summary, ranker="base")
        diagnostics.remember(self.root, new)
        self.assertEqual(new["previous"], old)
        self.assertNotIn("previous", json.loads(path.read_bytes()))
        previous = path.read_bytes()
        failed = dict(summary, warnings=[])
        with patch.object(Path, "replace", side_effect=OSError()):
            diagnostics.remember(self.root, failed)
        self.assertIn("history", failed["warnings"])
        self.assertEqual(path.read_bytes(), previous)
        self.assertEqual(list(self.root.glob("tmp*")), [])

    def test_history_upgrades_older_baselines_and_ignores_non_numeric_measurements(self):
        summary = dict(format="equipment-diagnostics-v1", ranker="nano", rounds=1, warnings=[],
                       profiles={"reranked": dict(hit_at_1=.5, context_recall=.7, p95_context_ms=85, cases=12, failed=1)})
        diagnostics.remember(self.root, summary)
        current = dict(summary, stages={"reranked": {"embedding_calls": 12, "embedding_ms": 8.5}})
        current["profiles"]["reranked"]["mean_context_tokens"] = 123
        diagnostics.remember(self.root, current)
        self.assertNotIn("embedding_ms", current["previous"])
        path = self.root / "diagnostics.json"
        saved = json.loads(path.read_bytes())
        saved["embedding_ms"] = "private"
        path.write_text(json.dumps(saved))
        followup = dict(summary)
        diagnostics.remember(self.root, followup)
        previous = followup["previous"]
        self.assertEqual(previous["embedding_calls"], 12)
        self.assertEqual(previous["mean_context_tokens"], 123)
        self.assertNotIn("embedding_ms", previous)

    def test_growth_requires_repeated_live_allocation_increases_on_the_same_gpu(self):
        def point(size, gpu="0"):
            return dict(devices={gpu: dict(allocated_mib=size)})
        self.assertTrue(diagnostics._growing(dict(rounds=[point(10), point(15), point(20)])))
        for samples in ([point(10), point(20)], [point(10), point(15), point(15)],
                        [point(10), point(15), point(20, "1")]):
            self.assertFalse(diagnostics._growing(dict(rounds=samples)))

    def test_shared_gpu_counters_and_fallback_signals(self):
        state = dict(gpu_index=0, allocated_mib=1800, reserved_mib=2000, peak_reserved_mib=2200)
        model = SimpleNamespace(resource_status=lambda: state)
        sample = diagnostics._sample(dict(embedding=model, reranker=model), {"free": 2468})
        self.assertEqual(sample["free_mib"], 2468)
        self.assertEqual(list(sample["devices"]), ["0"])
        self.assertEqual(sample["devices"]["0"]["reserved_mib"], 2000)
        fallback = dict(loaded=True, new_loads=2, warm=False, fallback="cuda_oom", new_oom=1,
                        requested_device="cuda:0", device="cpu")
        flags = diagnostics._checks({"embedding": fallback}, {"reranked": {"embedding_calls": 2}},
                                   {"profiles": {}, "rerank_comparison": {"regressions": 1}}, {"status": "off"})
        self.assertCountEqual(flags, ["embedding_memory", "embedding_load", "embedding_gpu", "regression"])
