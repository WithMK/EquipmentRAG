"""R4 request lifecycle, load measurements and bounded indexing."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from app import __version__
from app.api import ApiApplication, ApiRequestError, EquipmentRagHttpServer
from app.embedding.batches import embed_batches
from app.embedding.embedding_service import EmbeddingError
from app.llm.base import LlmError, LlmResponse
from app.operations import WorkPool
from app.rag_service import RagService
from app.retrieval.sqlite_fts import SQLiteFtsStore, LexicalStoreError
from deploy.probe_service import ProbeFailure, percentile, run
from test_api import _config
from test_rag_service import FakeSearch, FakeDocumentSearch, _document_result, _result
import test_sqlite_fts


class OperationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = _config(self.root)
        self.started = threading.Event()
        self.release = threading.Event()
        self.pool = self.enterContext(ThreadPoolExecutor(4))
        self.addCleanup(self.release.set)
        self.llm = Mock()
        self.llm.chat.side_effect = self.generate
        self.search = FakeSearch([_result(1, "Check", "진공 응답")])
        self.app = ApiApplication(self.config, service_factory=self.service)
        self.query = {"source_type": "code", "query": "진공"}
        self.answer = {"source_type": "code", "question": "진공"}
        self.identity = "a" * 32

    def service(self, cfg, kind):
        search = self.search
        if kind == "document":
            search = FakeDocumentSearch([_document_result(1, chunk_id="doc", score=.9, text="진공 응답")])
        return RagService(cfg, source_type=kind, search=search, llm_client=self.llm)

    def generate(self, *args, **kwargs):
        self.started.set()
        if not self.release.wait(8):
            raise AssertionError("Generation did not unblock")
        return LlmResponse("진공 응답 [S1]", "test", "stop")

    def start_answer(self, kind="code"):
        future = self.pool.submit(self.app.dispatch, "POST", "/v1/answer",
                                  dict(self.answer, source_type=kind), request_id=self.identity)
        self.assertTrue(self.started.wait(2))
        return future

    def test_running_answer_does_not_block_retrieval_and_cancel_discards_output(self):
        future = self.start_answer()
        read = self.pool.submit(self.app.dispatch, "POST", "/v1/retrieve", self.query)
        self.assertEqual(read.result(timeout=2)[0], 200)
        self.assertFalse(future.done())
        self.assertEqual(self.app.dispatch("POST", "/v1/cancel", {"request_id": self.identity})[0], 202)
        self.release.set()
        with self.assertRaises(ApiRequestError) as error:
            future.result(timeout=2)
        self.assertEqual(error.exception.status, 409)
        self.assertEqual(self.app.dispatch("POST", "/v1/answer", self.answer, request_id=self.identity)[0], 200)

    def test_cancel_during_search_skips_generation(self):
        def waiting(*args, **kwargs):
            self.started.set()
            self.release.wait(5)
            return [_result(1, "Check", "진공")]
        self.search.search = waiting
        future = self.start_answer()
        self.app.dispatch("POST", "/v1/cancel", {"request_id": self.identity})
        self.release.set()
        with self.assertRaisesRegex(ApiRequestError, "cancelled"):
            future.result(timeout=2)
        self.llm.chat.assert_not_called()

    def test_cancel_after_retrieval_before_provider(self):
        def build_prompt(*args):
            self.app.dispatch("POST", "/v1/cancel", {"request_id": self.identity})
            return "placeholder"
        with patch("app.rag_service._build_user_message", side_effect=build_prompt):
            with self.assertRaisesRegex(ApiRequestError, "cancelled"):
                self.app.dispatch("POST", "/v1/answer", self.answer, request_id=self.identity)
        self.llm.chat.assert_not_called()

    def test_cancel_is_owner_scoped_and_waiters_are_bounded(self):
        pool = WorkPool(reads=1, wait_seconds=.03)
        with pool.admit("alpha", self.identity, False) as ticket:
            with self.assertRaises(ApiRequestError) as error:
                pool.cancel("beta", self.identity)
            self.assertEqual(error.exception.status, 404)
            ticket.check()
            with self.assertRaisesRegex(ApiRequestError, "already in use"):
                with pool.admit("alpha", self.identity, False):
                    self.fail()
            with self.assertRaisesRegex(ApiRequestError, "busy"):
                with pool.admit("beta", self.identity, False):
                    self.fail()
            with pool.generation, self.assertRaisesRegex(ApiRequestError, "expired"):
                with ticket.acquire(pool.generation):
                    self.fail()
        with self.assertRaisesRegex(ApiRequestError, "Request ID"):
            self.app.dispatch("POST", "/v1/retrieve", self.query, request_id="bad")

    def test_reject_answer_after_managed_index_change(self):
        self.app.ingestion = Mock()
        self.app.ingestion.store.search_blocked.return_value = False
        future = self.start_answer("document")
        with self.app._request_lock:
            pass
        self.release.set()
        with self.assertRaisesRegex(ApiRequestError, "Index changed"):
            future.result(timeout=2)

    def test_health_and_scoped_search_and_answer_readiness(self):
        self.assertEqual(self.app.dispatch("GET", "/health")[0], 200)
        self.assertEqual(self.app.dispatch("POST", "/v1/ready", self.query)[0], 503)
        self.assertFalse(self.config.chromadb.path.exists())
        self.config.chromadb.path.mkdir()
        (self.config.chromadb.path / "chroma.sqlite3").touch()
        status, report = self.app.dispatch("POST", "/v1/ready", self.query)
        self.assertEqual(status, 200)
        self.assertNotIn("진공", str(report))
        self.assertNotIn("sources", report)
        self.llm.chat.assert_not_called()
        self.assertEqual(self.app.dispatch("POST", "/v1/ready", dict(self.query, query="E-999"))[0], 503)
        self.llm.chat.side_effect = LlmError("private model error")
        status, report = self.app.dispatch("POST", "/v1/ready", dict(self.query, check_answer=True))
        self.assertEqual((status, report["reason"]), (503, "answer_held"))
        self.assertNotIn("private", str(report))
        self.assertEqual(self.app.dispatch("POST", "/v1/ready", self.query)[0], 200)

    def test_soak_tool_warms_and_counts_real_http_requests(self):
        self.config.chromadb.path.mkdir()
        (self.config.chromadb.path / "chroma.sqlite3").touch()
        server = self.enterContext(EquipmentRagHttpServer(("127.0.0.1", 0), self.app))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        rows = []
        args = dict(query="진공", kind="code", port=server.server_port, users=3, seconds=.025,
                    interval=.01, timeout=5, target_ms=5000, key="", version=__version__, emit=rows.append)
        try:
            result = run(**args)
            self.assertTrue(result["passed"])
            self.assertEqual(result["successes"], 3 * result["rounds"])
            self.assertNotIn("진공", json.dumps(rows, ensure_ascii=False))
            self.assertFalse(run(**args, expected_files=["unexpected"])["passed"])
            with self.assertRaises(ProbeFailure):
                run(**dict(args, version="wrong"))
        finally:
            server.shutdown()
        self.assertEqual(percentile({13: 19, 2001: 1}, .95), 13)
        self.assertEqual(percentile({13: 18, 2001: 2}, .95), 2001)


class BatchTests(unittest.TestCase):
    def test_embedding_batch_length_and_dimension(self):
        provider = Mock()
        provider.embed_documents.side_effect = lambda texts: [[float(text), 1.] for text in texts]
        data = embed_batches(provider, map(str, range(7)), 3)
        self.assertEqual([len(c.args[0]) for c in provider.embed_documents.call_args_list], [3, 3, 1])
        self.assertEqual([v[0] for v in data], list(range(7)))
        for responses in (([[1]], []), ([[1]], [[1, 2]]), ([[1]], [[float("nan")]])):
            provider.embed_documents.side_effect = responses
            with self.assertRaises(EmbeddingError):
                embed_batches(provider, ["1", "2"], 1)

    def test_fts_variable_limit_and_atomic_replacement(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        store = SQLiteFtsStore(root / "fts.db")
        self.addCleanup(store.close)
        db = store._get_connection()
        db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 32)
        rows = [test_sqlite_fts.SQLiteFtsStoreTests._code_record(str(i), "vacuum") for i in range(85)]
        self.assertEqual(store.upsert(rows), 85)
        with self.assertRaises(LexicalStoreError):
            store.upsert([*rows[:-1], replace(rows[-1], document="")])
        self.assertEqual(store.count(), 85)
        self.assertEqual(store.upsert(rows), 85)
        self.assertEqual(store.delete_by_ids([row.id for row in rows]), 85)
        self.assertEqual(store.count(), 0)
