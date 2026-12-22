"""Exercise both KURE profiles and the shared CUDA allocator without model downloads."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import gc
import json
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

from app import document_indexer, indexer
from app.api import ApiApplication
from app.cli import _load_command_config, build_parser
from app.config import ConfigError, load_config
from app.embedding.embedding_service import LocalEmbeddingService
from app.model_runtime import _gpu_lease
from app.retrieval.reranker import LocalCrossEncoderReranker, RerankerError
from test_resource_embedding import FakeOOM, PROFILE, ResourceFixture


class RerankerTests(ResourceFixture):
    def setUp(self):
        super().setUp()
        (self.root / "config").mkdir()
        self.path = self.root / "config/runtime.yaml"
        self.raw = PROFILE.read_text(encoding="utf8")
        self.path.write_text(self.raw, encoding="utf8")
        self.base = load_config(self.path)
        self.nano = load_config(self.path, reranker="nano")
        self.base.embedding.model_path.mkdir(parents=True)
        self.nano.search.reranker_model_path.mkdir()
        folder = self.base.search.reranker_model_path
        (folder / "1_LogitScore").mkdir(parents=True)
        for name in ("modules.json", "1_LogitScore/config.json", "chat_template.jinja"):
            (folder / name).touch()
        self.predict = Mock(side_effect=lambda pairs, **kw: list(range(len(pairs))))
        self.cross = Mock(return_value=SimpleNamespace(predict=self.predict))
        sys.modules["sentence_transformers"].CrossEncoder = self.cross
        sys.modules["torch"].bfloat16 = "bf16"
        sys.modules["torch"].float32 = "fp32"

    def test_shipped_defaults_and_overrides_preserve_both_indexes(self):
        for filename in PROFILE.parent.glob("*.yaml"):
            cfg = load_config(filename)
            self.assertEqual(cfg.embedding.model_path.name, "bge-m3")
            self.assertEqual(cfg.search.reranker, "base")
            self.assertEqual(cfg.search.reranker_device, "cuda:0")
            self.assertEqual(cfg.embedding.vram_limit_mib, 6144)
        self.assertEqual(self.base.search.reranker_batch_size, 2)
        self.assertEqual(self.nano.search.reranker_batch_size, 8)
        off = load_config(self.path, reranker="off")
        self.assertIsNone(off.search.reranker_model_path)
        self.assertIsNone(LocalCrossEncoderReranker.shared(off))
        self.assertIsNone(ApiApplication(off).dispatch("GET", "/v1/resources")[1]["reranker"])
        for config in (self.nano, off):
            self.assertEqual(self.base.embedding, config.embedding)
            self.assertEqual(indexer._settings_fingerprint(self.base), indexer._settings_fingerprint(config))
            self.assertEqual(document_indexer._settings_fingerprint(self.base, self.base.document),
                             document_indexer._settings_fingerprint(config, config.document))
        self.assertEqual(self.nano.search.reranker_model_path, self.root / "models/KURE-Reranker-nano")
        self.cross.assert_not_called()

    def test_cli_selection_and_legacy_local_path(self):
        parser = build_parser()
        args = ["search", "이송", "--config", str(self.path)]
        nano = _load_command_config(parser.parse_args(args + ["--reranker", "nano"]))
        self.assertEqual(nano.search, self.nano.search)
        with self.assertRaises(ConfigError):
            _load_command_config(parser.parse_args(args + ["--reranker-device", "cuda:x"]))
        custom = _load_command_config(parser.parse_args(args + [
            "--reranker-model-path", str(self.root), "--reranker-device", "cpu"]))
        self.assertEqual(custom.search.reranker, "custom")
        self.assertEqual(LocalCrossEncoderReranker.shared(custom).score("q", ["d"]), [0.])
        self.cross.assert_called_once_with(str(self.root), device="cpu", local_files_only=True,
                                           trust_remote_code=False)
        self.assertEqual(load_config(self.path).search, self.base.search)

    def test_invalid_selection_or_gpu_options_are_rejected(self):
        for line in ("reranker: large", "reranker: true", "reranker_batch_size: false",
                     "reranker_batch_size: 0", "reranker_max_length: 8193",
                     "reranker_precision: int8", "reranker_cpu_fallback: 1",
                     "reranker_device: gpu", "reranker_model_path: ./conflict"):
            with self.subTest(line=line):
                key = "  " + line.split(":")[0] + ":"
                raw = "\n".join(row for row in self.raw.splitlines() if not row.startswith(key))
                self.path.write_text(raw.replace("\nllm:", f"  {line}\nllm:"), encoding="utf8")
                with self.assertRaises(ConfigError):
                    load_config(self.path)

    def test_lazy_concurrent_api_services_and_indexing_share_one_gpu_lease(self):
        api = ApiApplication(self.base)
        rankers = [api._service(kind)._reranker for kind in ("document", "code", "all")]
        self.assertEqual(len(set(rankers)), 1)
        self.assertIs(LocalCrossEncoderReranker.shared(self.base), rankers[0])
        embedding = indexer.IncrementalSourceIndexer(self.base)._embedding
        self.assertFalse(api.dispatch("GET", "/v1/resources")[1]["reranker"]["loaded"])
        self.cross.assert_not_called()
        gate = threading.Lock()

        def inference(values, **kw):
            self.assertTrue(gate.acquire(blocking=False))
            try:
                time.sleep(.01)
                return [[1]]
            finally:
                gate.release()

        self.predict.side_effect = self.encoder.side_effect = inference
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(r.score, "모터", ["AX12"]) for r in rankers]
            futures.extend(pool.submit(embedding.embed_query, "이송") for _ in range(4))
            self.assertEqual([f.result() for f in futures], [[1.]] * 7)
        self.cross.assert_called_once_with(str(self.base.search.reranker_model_path),
                                           local_files_only=True, trust_remote_code=False,
                                           device="cuda:0", max_length=8192, model_kwargs={"dtype": "bf16"})
        self.factory.assert_called_once()
        self.cuda.set_per_process_memory_fraction.assert_called_once_with(6144 / 32768, 0)
        status = api.dispatch("GET", "/v1/resources")[1]
        self.assertNotIn(str(self.root), json.dumps(status, ensure_ascii=False))
        for key in ("embedding", "reranker"):
            self.assertEqual(status[key]["effective_limit_mib"], 6144)
            self.assertEqual(status[key]["load_count"], 1)
            self.assertEqual(status[key]["device"], "cuda:0")
        self.assertEqual(status["reranker"]["profile"], "base")

    def test_external_gpu_owner_and_zero_weight(self):
        disabled = replace(self.base, search=replace(self.base.search, reranker_weight=0.0))
        self.assertIsNone(LocalCrossEncoderReranker.shared(disabled))
        with _gpu_lease(0):
            r = LocalCrossEncoderReranker.shared(self.base)
            r.load()
            self.assertEqual(r.resource_status()["fallback"], "cuda_busy")
            self.assertEqual(r.resource_status()["device"], "cpu")
            self.cuda.set_per_process_memory_fraction.assert_not_called()
        r.load()
        self.cross.assert_called_once()

    def test_tighter_budget_is_visible_to_both_roles(self):
        e = LocalEmbeddingService.shared(self.base.embedding)
        e.load()
        config = replace(self.base, embedding=replace(self.base.embedding, vram_limit_mib=5120))
        r = LocalCrossEncoderReranker.shared(config)
        r.load()
        self.assertEqual(e.resource_status()["effective_limit_mib"], 5120)
        self.assertEqual(r.resource_status()["effective_limit_mib"], 5120)

    def test_reranker_first_does_not_block_embedding_or_release_its_lock(self):
        r = LocalCrossEncoderReranker.shared(self.nano)
        r.load()
        other = LocalCrossEncoderReranker.shared(self.base)
        other.load()
        self.assertEqual(other.resource_status()["fallback"], "cuda_busy")
        e = LocalEmbeddingService.shared(self.base.embedding)
        e.load()
        self.assertEqual(e.info.device, "cuda:0")
        del r
        self.assertIsNone(_gpu_lease(0))
        del e
        # tearDown must now be able to acquire the lease.

    def test_second_role_cannot_increase_an_existing_tighter_budget(self):
        e = LocalEmbeddingService(replace(self.base.embedding, vram_limit_mib=4096))
        e.load()
        r = LocalCrossEncoderReranker.shared(self.nano)
        r.load()
        self.assertEqual(r.resource_status()["effective_limit_mib"], 4096)
        self.cuda.set_per_process_memory_fraction.assert_called_once_with(4096 / 32768, 0)
        del e
        self.assertIsNone(_gpu_lease(0))

    def test_nano_oom_halves_actual_batch_and_retries_identical_pairs(self):
        r = LocalCrossEncoderReranker.shared(self.nano)
        self.predict.side_effect = [FakeOOM, FakeOOM, [3, 1, 2, 4], [9]]
        self.assertEqual(r.score("q", ["c", "a", "b", "d"]), [3, 1, 2, 4])
        self.assertEqual(r.score("q", ["z"]), [9])
        calls = self.predict.call_args_list
        self.assertEqual([c.kwargs["batch_size"] for c in calls], [8, 2, 1, 1])
        self.assertEqual(calls[0].args, calls[2].args)
        self.assertEqual(r.resource_status()["oom_count"], 2)
        self.assertEqual(r.resource_status()["device"], "cuda:0")
        self.cross.assert_called_once()

    def test_fallback_preserves_embedding_and_never_retries_gpu(self):
        e = LocalEmbeddingService.shared(self.base.embedding)
        e.load()
        self.predict.side_effect = [FakeOOM, [1], [2]]
        r = LocalCrossEncoderReranker.shared(self.base)
        self.assertEqual(r.score("q", ["a"]), [1.])
        self.assertEqual(r.score("q", ["b"]), [2.])
        self.assertEqual(r.resource_status()["fallback"], "cuda_predict_oom")
        self.assertEqual(r.resource_status()["load_count"], 2)
        self.assertEqual([c.kwargs["device"] for c in self.cross.call_args_list], ["cuda:0", "cpu"])
        self.assertEqual(self.cross.call_args.kwargs["model_kwargs"], {"dtype": "auto"})
        self.assertIsNone(_gpu_lease(0))
        self.assertEqual(e.embed_query("q"), [0.])
        self.factory.assert_called_once()

    def test_load_oom_and_unavailable_cuda_keep_selected_model(self):
        self.cross.side_effect = [FakeOOM, self.cross.return_value, self.cross.return_value]
        r = LocalCrossEncoderReranker.shared(self.base)
        r.load()
        self.assertEqual(r.resource_status()["fallback"], "cuda_load_oom")
        self.assertEqual(r.resource_status()["profile"], "base")
        self.cuda.is_available.return_value = False
        n = LocalCrossEncoderReranker.shared(self.nano)
        n.load()
        self.assertEqual(n.resource_status()["fallback"], "cuda_unavailable")
        self.assertEqual(n.resource_status()["profile"], "nano")

    def test_disabled_fallback_load_error_releases_only_its_own_slot(self):
        self.cross.side_effect = [FakeOOM, self.cross.return_value]
        config = replace(self.base, search=replace(self.base.search, reranker_cpu_fallback=False))
        with self.assertRaisesRegex(RerankerError, "disabled"):
            LocalCrossEncoderReranker.shared(config).load()
        r = LocalCrossEncoderReranker.shared(self.nano)
        r.load()
        self.assertEqual(r.resource_status()["device"], "cuda:0")

    def test_bad_model_bad_predictions_and_missing_export_do_not_trigger_cpu(self):
        r = LocalCrossEncoderReranker.shared(self.base)
        self.cross.side_effect = [ValueError, self.cross.return_value]
        with self.assertRaisesRegex(RerankerError, "Unable to load"):
            r.load()
        self.predict.side_effect = [ValueError, [float("nan")], [1, 2]]
        for msg in ("prediction failed", "non-finite", "score count"):
            with self.assertRaisesRegex(RerankerError, msg):
                r.score("q", ["a"])
        self.assertIsNone(r.resource_status()["fallback"])
        del r
        gc.collect()
        (self.base.search.reranker_model_path / "modules.json").unlink()
        with self.assertRaisesRegex(RerankerError, "Incomplete"):
            LocalCrossEncoderReranker.shared(self.base).load()
        self.assertEqual(self.cross.call_count, 2)
