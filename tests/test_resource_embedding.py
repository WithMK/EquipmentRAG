"""Exercise sharing, memory pressure and launcher behavior without downloading models."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from app.api import ApiApplication
from app.config import ConfigError, load_config
from app.document_indexer import IncrementalDocumentIndexer
from app.embedding.embedding_service import EmbeddingError, LocalEmbeddingService
from app.model_runtime import _gpu_lease
from app.indexer import IncrementalSourceIndexer
from app.ingestion import IngestionError, IngestionWorker
from deploy import launcher
from test_api import _config

PROFILE = launcher.SOURCE / "config/qwen27b-32k.example.yaml"
MIB = 2**20


class FakeOOM(RuntimeError):
    pass


class ResourceFixture(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.cfg = _config(self.root)
        self.cfg.embedding.model_path.mkdir()
        self.gpu = replace(load_config(PROFILE).embedding, model_path=self.cfg.embedding.model_path)
        self.enterContext(patch("app.model_runtime.tempfile.gettempdir", return_value=str(self.root)))
        self.enterContext(patch("app.model_runtime._cuda_limits", {}))
        self.cuda = SimpleNamespace(
            memory=SimpleNamespace(get_per_process_memory_fraction=Mock(return_value=1.0)),
            is_available=Mock(return_value=True), OutOfMemoryError=FakeOOM, empty_cache=Mock(),
            get_device_properties=lambda i: SimpleNamespace(total_memory=32768*MIB),
            set_per_process_memory_fraction=Mock(), mem_get_info=lambda i: (8000*MIB, 32768*MIB),
            memory_allocated=lambda i: 1100*MIB, memory_reserved=lambda i: 1200*MIB,
            max_memory_reserved=lambda i: 2200*MIB,
        )
        self.encoder = Mock(side_effect=lambda texts, **opts: [[i] for i, _ in enumerate(texts)])
        self.model = SimpleNamespace(get_embedding_dimension=lambda: 1, encode=self.encoder)
        self.factory = Mock(return_value=self.model)
        self.enterContext(patch.dict(sys.modules, {
            "torch": SimpleNamespace(cuda=self.cuda, float16="fp16"),
            "sentence_transformers": SimpleNamespace(SentenceTransformer=self.factory),
        }))

    def tearDown(self):
        # POSIX can unlink an open file, so check ownership before removing
        # the fixture on both platforms.
        lease = _gpu_lease(0)
        self.assertIsNotNone(lease, "Service retained the CUDA lease after the test")
        lease.close()


class ResourceTests(ResourceFixture):
    def test_search_index_and_concurrent_requests_share_one_encoder(self):
        cfg = replace(self.cfg, embedding=self.gpu)
        api = ApiApplication(cfg)
        both = api._service("all")
        models = [api._service("document")._search._embedding, api._service("code")._search._embedding,
                  both._document_search._embedding, both._code_search._embedding,
                  IncrementalDocumentIndexer(cfg)._embedding, IncrementalSourceIndexer(cfg)._embedding]
        self.assertEqual(len(set(models)), 1)
        self.assertFalse(api.dispatch("GET", "/v1/resources")[1]["embedding"]["loaded"])
        self.factory.assert_not_called()
        gate = threading.Lock()

        def run(texts, **opts):
            self.assertTrue(gate.acquire(blocking=False))
            try:
                time.sleep(.005)
                return [[1]]
            finally:
                gate.release()

        self.encoder.side_effect = run
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(s.embed_query, "진공") for s in models]
            self.assertEqual([f.result() for f in futures], [[1.0]] * 6)
        self.factory.assert_called_once_with(str(self.gpu.model_path), device="cuda:0",
                                             local_files_only=True, model_kwargs={"dtype": "fp16"})
        self.cuda.set_per_process_memory_fraction.assert_called_once_with(6144/32768, 0)
        data = api.dispatch("GET", "/v1/resources")[1]["embedding"]
        self.assertEqual((data["free_mib"], data["peak_reserved_mib"]), (8000, 2200))
        self.assertNotIn(str(self.root), str(data))
        self.assertIsNot(LocalEmbeddingService.shared(self.cfg.embedding), models[0])

    def test_driver_counter_failure_does_not_disable_management_or_reload_model(self):
        api = ApiApplication(replace(self.cfg, embedding=self.gpu))
        service = LocalEmbeddingService.shared(self.gpu)
        service.load()

        def unavailable(index):
            raise RuntimeError("driver temporarily unavailable")

        for counter in ("mem_get_info", "memory_reserved"):
            with self.subTest(counter=counter), patch.object(self.cuda, counter, unavailable):
                status, result = api.dispatch("GET", "/v1/resources")
                self.assertEqual(status, 200)
                info = result["embedding"]
                self.assertTrue(info["memory_unavailable"])
                self.assertTrue(info["loaded"])
                self.assertNotIn("free_mib", info)
        recovered = api.dispatch("GET", "/v1/resources")[1]["embedding"]
        self.assertNotIn("memory_unavailable", recovered)
        self.assertEqual((recovered["gpu_index"], recovered["free_mib"]), (0, 8000))
        self.factory.assert_called_once()

    def test_oom_retries_preserve_order_and_stick_to_reduced_batch(self):
        service = LocalEmbeddingService(self.gpu)
        # Raise fresh errors. A mock storing exception instances also stores
        # their tracebacks, keeping the service and its OS lock alive.
        def encode(texts, batch_size, **options):
            if batch_size == 4:
                raise FakeOOM()
            if batch_size == 2:
                raise RuntimeError("CUDA out of memory")
            return [[ord(text) - ord("a") + 1] for text in texts]

        self.encoder.side_effect = encode
        self.assertEqual(service.embed_documents(["a","b","c","d"]), [[1], [2], [3], [4]])
        self.assertEqual(service.embed_query("e"), [5])
        self.assertEqual([c.kwargs["batch_size"] for c in self.encoder.call_args_list], [4, 2, 1, 1])
        self.assertEqual(service.resource_status()["oom_count"], 2)
        self.factory.assert_called_once()

    def test_single_query_oom_falls_back_once_and_no_cuda_returns_to_service(self):
        self.encoder.side_effect = [FakeOOM, [[3]], [[4]]]
        service = LocalEmbeddingService(self.gpu)
        self.assertEqual(service.embed_query("a"), [3])
        self.assertEqual(service.embed_query("b"), [4])
        self.assertEqual([c.kwargs["device"] for c in self.factory.call_args_list], ["cuda:0", "cpu"])
        self.assertNotIn("model_kwargs", self.factory.call_args.kwargs)
        self.assertEqual(service.resource_status()["fallback"], "cuda_encode_oom")
        self.assertEqual(service.info.device, "cpu")

    def test_oom_loading_and_disabled_fallback(self):
        self.factory.side_effect = [FakeOOM, FakeOOM, self.model]
        service = LocalEmbeddingService(replace(self.gpu, cpu_fallback=False))
        with self.assertRaisesRegex(EmbeddingError, "disabled"):
            service.load()
        retry = LocalEmbeddingService(self.gpu)
        retry.load()
        self.assertEqual(retry.resource_status()["fallback"], "cuda_load_oom")

    def test_unavailable_and_corrupt_model_are_distinct(self):
        self.cuda.is_available.return_value = False
        self.assertEqual(LocalEmbeddingService(self.gpu).info.device, "cpu")
        self.cuda.is_available.return_value = True
        self.factory.side_effect = ValueError("bad model")
        with self.assertRaisesRegex(EmbeddingError, "Unable to load"):
            LocalEmbeddingService(self.gpu).load()
        self.assertEqual(self.factory.call_count, 2)

    def test_allocator_failure_cannot_bypass_limit_on_retry(self):
        service = LocalEmbeddingService(self.gpu)
        self.cuda.set_per_process_memory_fraction.side_effect = [RuntimeError, None]
        self.cuda.memory.get_per_process_memory_fraction.return_value = .125
        with self.assertRaises(EmbeddingError):
            service.load()
        self.factory.assert_not_called()
        service.load()
        self.cuda.set_per_process_memory_fraction.assert_called_with(.125, 0)
        self.assertEqual(service.resource_status()["effective_limit_mib"], 4096)

    def test_allocator_oom_releases_lock_for_the_next_service(self):
        self.cuda.set_per_process_memory_fraction.side_effect = [FakeOOM, None]
        service = LocalEmbeddingService(self.gpu)
        self.assertEqual(service.info.device, "cpu")
        self.assertEqual(LocalEmbeddingService(self.gpu).info.device, "cuda:0")

    def test_managed_process_lock_is_released_by_os(self):
        command = [sys.executable, "-c", (
            "from app.model_runtime import _gpu_lease; import tempfile,sys; "
            "tempfile.tempdir=sys.argv[1]; stream=_gpu_lease(0); print(bool(stream))"
        ), str(self.root)]
        service = LocalEmbeddingService(self.gpu)
        service.load()
        self.assertEqual(subprocess.check_output(command, text=True).strip(), "False")
        other = LocalEmbeddingService(replace(self.gpu, batch_size=2))
        other.load()
        self.assertEqual(other.resource_status()["fallback"], "cuda_busy")
        del service
        self.assertEqual(subprocess.check_output(command, text=True).strip(), "True")

    def test_legacy_journal_accepts_runtime_changes_only(self):
        root = self.root / "uploads"
        worker = IngestionWorker(self.cfg, root)
        with closing(worker.store.connect()) as db, db:
            value = json.loads(db.execute("select value from binding").fetchone()[0])
            value["embedding"].update(batch_size=8, device="cpu")
            db.execute("update binding set value=?", (json.dumps(value),))
        IngestionWorker(replace(self.cfg, embedding=self.gpu), root)
        with self.assertRaises(IngestionError):
            IngestionWorker(replace(self.cfg, embedding=replace(self.gpu, normalize_embeddings=False)), root)

    def test_profile_and_launcher_do_not_start_a_second_llm(self):
        (self.root / "documents").mkdir()
        (self.root / "config").mkdir()
        path = self.root / "config/runtime.yaml"
        raw = PROFILE.read_text(encoding="utf8")
        path.write_text(raw, encoding="utf8")
        launcher.configure(self.root)
        self.assertEqual(launcher.CFG.llm.context_tokens, 32768)
        self.assertEqual(launcher.CFG.search.reranker_device, "cuda:0")
        self.assertEqual(launcher.CFG.search.reranker, "base")
        with patch.dict(sys.modules, {"msvcrt": Mock()}), patch.object(launcher, "run_server") as run, \
                patch.object(launcher.subprocess, "Popen") as spawn:
            launcher.serve()
            run.assert_called_once()
            spawn.assert_not_called()
        self.assertFalse((launcher.STATE / "service.pid").exists())
        path.write_text(raw.replace("127.0.0.1", "other.host"), encoding="utf8")
        with self.assertRaises(ValueError):
            launcher.configure(self.root)
        for before, after in [("cuda:0", "cpu"), ("float16", "float8"), ("6144", "false"),
                              ("32768", "5120"), ("4096", "0"), ("1024", "-1"), ("llama_cpp", "ollama")]:
            path.write_text(raw.replace(before, after), encoding="utf8")
            with self.subTest(change=after), self.assertRaises(ConfigError):
                load_config(path)
