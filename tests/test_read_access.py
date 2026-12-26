"""Exercise the API with an actual published Chroma/FTS generation, offline."""
import os
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from app import generations
from app.api import ApiApplication, ApiRequestError, serve
from app.config import ConfigError, load_config
from app.embedding.embedding_service import LocalEmbeddingService
from app.evidence import answer_issue, context_issue
from app.llm.base import LlmError, LlmResponse
from app.rag_service import RagService, RagSource
from test_document_indexer import FakeEmbedding


class ReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = cls.enterClassContext(tempfile.TemporaryDirectory())
        root = Path(tmp) / "lab"
        shutil.copytree(Path(__file__).resolve().parents[1] / "examples/r0", root,
                        ignore=shutil.ignore_patterns("models", "state", "logs", "results"))
        for project in ("other", "lab"):
            file = root / "docs" / (project + ".md")
            file.write_text("E-024 hidden document", encoding="utf-8")
            equipment = "other" if project == "lab" else "lab"
            file.with_suffix(".md.metadata.yaml").write_text(
                f"project: {project}\nequipment: {equipment}\nrevision: x1\ndocument_id: {project}\n",
                encoding="utf-8")
        sample = root / "docs" / "Pressure-r3.md"
        sample.write_text(
            "# 감지 절차\n\nE-731 압력 신호 확인\n\n"
            "조명 배치도와 기구 도면은 별도 부록에 수록되어 있다.\n\n"
            "주의 자동 운전 중 변경 금지\n\n지연은 250ms 이하", encoding="utf-8")
        sample.with_suffix(".md.metadata.yaml").write_text(
            "project: lab\nequipment: lab\nrevision: r3\ndocument_id: pressure\nunit: Pressure\n",
            encoding="utf-8")
        path = root / "config/hybrid.yaml"
        with path.open("a", encoding="utf-8") as stream:
            stream.write("\ngeneration_root: ./generations\n")
        config = load_config(path, resolve_generation=False)
        identity = generations.build(config, "all", embedding=FakeEmbedding())["id"]
        generations.switch(config, identity)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(f"""
read_access:
  - token_env: LAB_DOC
    equipment: lab
    project: lab
    software_build: test-1
    generation: "{identity}"
    allow_answer: true
  - token_env: LAB_RETRIEVE
    equipment: lab
    project: lab
    repository: code
    software_build: test-1
    generation: "{identity}"
""")
        cls.config = load_config(path)
        cls.enterClassContext(patch.dict(os.environ, LAB_DOC="d"*32, LAB_RETRIEVE="r"*32))
        cls.enterClassContext(patch.object(LocalEmbeddingService, "dimension", 3))
        cls.enterClassContext(patch.object(LocalEmbeddingService, "embed_query", return_value=[0., 1., 0.]))

    def setUp(self):
        self.llm = Mock()
        self.app = ApiApplication(self.config, service_factory=lambda cfg, kind:
                                  RagService(cfg, source_type=kind, llm_client=self.llm))
        self.addCleanup(self.close_readers, self.app)
        self.doc = "Bearer " + "d"*32
        self.mixed = "Bearer " + "r"*32
        self.request = dict(query="E-024", source_type="document", include_content=True)

    @staticmethod
    def close_readers(app):
        # Windows cannot remove a temporary generation while Chroma maps its files.
        for service in app._services.values():
            for reader in (service._search, service._code_search, service._document_search):
                if reader is not None and reader._vector_store is not None:
                    reader._vector_store.close()
            if service._lexical_store is not None:
                service._lexical_store.close()

    def denied(self, path, data, key, status=403):
        with self.assertRaises(ApiRequestError) as exc:
            self.app.dispatch("POST", path, data, key)
        self.assertEqual(exc.exception.status, status)

    def test_fail_closed(self):
        with self.assertRaisesRegex(ApiRequestError, "read_access"):
            serve(replace(self.config, read_access=()), host="0.0.0.0", allow_remote=True)
        grant = self.config.read_access[0]
        with self.assertRaises(ConfigError):
            ApiApplication(replace(self.config, generation_id="b"*32))
        with self.assertRaises(ConfigError):
            ApiApplication(replace(self.config, read_access=(grant, grant)))
        with self.assertRaises(ConfigError):
            ApiApplication(self.config, ingestion_key="d"*32)
        with patch.dict(os.environ, LAB_DOC=""):
            with self.assertRaises(ConfigError):
                ApiApplication(self.config)
        self.assertNotIn("equipment", self.app.dispatch("GET", "/health")[1])
        with self.assertRaises(ApiRequestError) as restricted:
            self.app.dispatch("GET", "/v1/resources", authorization=self.doc)
        self.assertEqual(restricted.exception.status, 404)
        self.denied("/v1/context", {"query": "E-731", "used_tokens": 0}, self.mixed)
        self.denied("/v1/scope", {}, "", 401)
        self.denied("/v1/retrieve", self.request, "Bearer wrong", 401)
        self.denied("/v1/retrieve", dict(self.request, source_type="all"), self.doc)
        self.denied("/v1/answer", {"question": "test"}, self.mixed)
        self.denied("/v1/answer", {"question": "test", "source_type": "document",
                                   "conversation": []}, self.doc)
        self.llm.chat.assert_not_called()

    def test_readiness_obeys_scope_and_does_not_return_evidence(self):
        request = {"source_type": "document", "query": "E-024"}
        self.denied("/v1/ready", request, "", 401)
        self.denied("/v1/ready", dict(request, check_answer=True), self.mixed)
        self.denied("/v1/ready", dict(request, filters={"document": {"project": "other"}}), self.doc)
        status, body = self.app.dispatch("POST", "/v1/ready", request, self.doc)
        self.assertEqual(status, 200)
        self.assertNotIn("E-024", str(body))
        self.assertNotIn("lab", str(body))
        self.llm.chat.assert_not_called()
        self.llm.chat.return_value = LlmResponse("500ms [S1]", "test", "stop")
        self.assertEqual(self.app.dispatch("POST", "/v1/ready", dict(request, check_answer=True), self.doc)[0], 200)
        self.denied("/v1/cancel", {"request_id": "a"*32}, "", 401)
        with self.app._work.admit("LAB_DOC", "a"*32, False):
            self.denied("/v1/cancel", {"request_id": "a"*32}, self.mixed, 404)

    def test_agent_context_scope_generation_and_replay(self):
        self.denied("/v1/context", {"query": "E-024"}, "", 401)
        self.denied("/v1/context", {"query": "E-024"}, self.doc)
        req = dict(query="E-024는?", source_type="document")
        self.denied("/v1/context", dict(req, filters={"document": {"project": "other"}}), self.doc)
        data = self.app.dispatch("POST", "/v1/context", req, self.doc)[1]
        self.assertEqual(data["status"], "SUCCESS")
        self.assertEqual(data["scope"]["generation"], self.config.generation_id)
        self.assertNotIn("E-0240", str(data))
        self.assertNotIn("hidden", str(data))
        self.assertNotIn("file_path", str(data))
        ref = dict(evidence_id=data["sources"][0]["evidence_id"])
        self.denied("/v1/evidence", ref, "", 401)
        self.denied("/v1/evidence", ref, self.mixed, 404)
        self.denied("/v1/evidence", dict(ref, filters={}), self.doc, 400)
        detail = self.app.dispatch("POST", "/v1/evidence", ref, self.doc)[1]
        self.assertEqual(detail["source"]["record_id"], data["sources"][0]["record_id"])
        self.assertIn("500ms", detail["source"]["text"])
        self.assertNotIn("file_path", str(detail))
        with patch.object(Path, "read_text", return_value='{"current":"changed"}'):
            self.denied("/v1/evidence", ref, self.doc, 503)
            self.denied("/v1/context", req, self.doc, 503)
        self.llm.chat.assert_not_called()

    def test_agent_indexed_excerpt_and_original(self):
        req = dict(query="E-731", source_type="document")
        data = self.app.dispatch("POST", "/v1/context", req, self.doc)[1]
        full = self.app.dispatch("POST", "/v1/context", dict(req, compression=False), self.doc)[1]
        excerpt, = data["sources"]
        ref = dict(evidence_id=excerpt["evidence_id"])
        detail = self.app.dispatch("POST", "/v1/evidence", ref, self.doc)[1]
        self.assertEqual(detail["source"]["evidence_id"], excerpt["evidence_id"])
        self.assertNotEqual(detail["source"]["evidence_id"], full["sources"][0]["evidence_id"])
        self.assertEqual(detail["source"]["text"], full["sources"][0]["text"])
        self.assertFalse(detail["source"]["compressed"])
        self.assertTrue(excerpt["compressed"])
        self.assertIn("조명 배치도", detail["source"]["text"])
        self.assertNotIn("조명 배치도", excerpt["text"])
        for term in ("E-731", "주의", "250ms 이하"):
            self.assertIn(term, excerpt["text"])
        self.assertLess(data["stats"]["estimated_tokens"], full["stats"]["estimated_tokens"])
        self.llm.chat.assert_not_called()

    def test_verify_answer_checks_grant_and_generation(self):
        request = dict(query="E-731", source_type="document")
        data = self.app.dispatch("POST", "/v1/context", request, self.doc)[1]
        route = "/v1/verify-evidence"
        draft = dict(retrieval_id=data["retrieval_id"], answer="E-731 지연은 250ms 이하 [S1]")
        self.denied(route, draft, "", 401)
        self.denied(route, draft, self.mixed, 404)
        self.denied(route, dict(draft, filters={}), self.doc, 400)
        result = self.app.dispatch("POST", route, draft, self.doc)[1]
        self.assertEqual(result["status"], "PASS", result)
        self.assertEqual(result["scope"], data["scope"])
        self.assertNotIn("250ms", str(result))
        with patch.object(Path, "read_text", return_value='{"current":"changed"}'):
            self.denied(route, draft, self.doc, 503)
        self.llm.chat.assert_not_called()

    def test_agent_context_held_results_are_not_replayable(self):
        for query, limit in (("E-024와 E-104", 1), ("E-992", 8)):
            req = dict(query=query, source_type="all", max_sources=limit)
            data = self.app.dispatch("POST", "/v1/context", req, self.mixed)[1]
            self.assertIn(data["status"], {"NO_EVIDENCE", "INSUFFICIENT_EVIDENCE"})
            self.assertEqual(data["sources"], [])
            self.assertIsNone(data["retrieval_id"])

    def test_scoped_mcp_real_chroma_and_fts(self):
        import asyncio
        from test_mcp_server import HAS_MCP, exercise_client
        if not HAS_MCP:
            self.skipTest("Optional requirements-mcp.txt")
        _, scope, data, detail, _, valid, invalid = asyncio.run(
            exercise_client(self.app, key=self.mixed[7:], query="E-024 정렬 기준",
                            draft="E-024 기준은 500ms [D1]", wrong="E-024 기준은 500ms 이하 [D1]"))
        self.assertEqual(valid["status"], "PASS", valid)
        self.assertEqual(valid["scope"], data["scope"])
        self.assertEqual(invalid["status"], "REJECT")
        self.assertEqual(invalid["issues"][0]["code"], "CONDITION_MISMATCH")
        self.assertEqual(scope["scope"], data["scope"])
        self.assertEqual(data["status"], "SUCCESS")
        self.assertEqual({s["source_type"] for s in data["sources"]}, {"code", "document"})
        self.assertEqual(data["sources"][0]["record_id"], detail["source"]["record_id"])
        self.assertNotIn("hidden", str(data))
        self.assertNotIn("E-0240", str(data))
        self.llm.chat.assert_not_called()

    def test_override_and_history(self):
        for key, value in (("equipment", "other"), ("project", "other"), ("is_latest", None),
                           ("is_latest", 1), ("is_latest", False), ("document_status", "obsolete")):
            self.denied("/v1/retrieve", dict(self.request, filters={"document": {key: value}}), self.doc)
        self.denied("/v1/retrieve", dict(self.request, source_type="code",
                    filters={"code": {"repository": "other"}}), self.mixed)
        for request in (dict(self.request, filters={"document": {"revision": "r1"}}),
                        dict(self.request, query="E-992")):
            self.assertEqual(self.app.dispatch("POST", "/v1/retrieve", request, self.doc)[1]["sources"], [])

    def test_quality_shares_model_across_published_search_modes(self):
        import weakref
        from app.quality_run import run

        queries = []
        def embed(service, query):
            if queries:
                self.assertIs(queries[0](), service)
            queries.append(weakref.ref(service))
            return [0., 1., 0.]

        with tempfile.TemporaryDirectory() as temp, patch.object(LocalEmbeddingService, "embed_query", embed):
            path = Path(temp) / "cases.jsonl"
            path.write_text('{"id":"one","query":"E-731","source_type":"document",'
                            '"expected":[{"document_id":"pressure","contains":"E-731"}]}', encoding="utf8")
            result = run(self.config, path, reader_env="LAB_DOC", modes=("semantic", "hybrid"))
        self.assertGreaterEqual(len(queries), 2)
        self.assertEqual(set(result["profiles"]), {"semantic", "hybrid"})

    def test_mixed_retrieval_and_cached_reader(self):
        scope = self.app.dispatch("POST", "/v1/scope", {}, self.mixed)[1]["scope"]
        self.assertEqual(scope["software_build"], "test-1")
        for kind, key in (("all", self.mixed), ("document", self.doc), ("document", self.mixed)):
            data = self.app.dispatch("POST", "/v1/retrieve", dict(self.request, source_type=kind), key)[1]
            self.assertEqual(data["scope"]["generation"], self.config.generation_id)
            self.assertEqual({s["source_type"] for s in data["sources"]},
                             {"code", "document"} if kind == "all" else {"document"})
            self.assertNotIn("hidden", str(data))
            self.assertNotIn("E-0240", str(data))
            for item in data["sources"]:
                self.assertNotIn("file_path", item)
                self.assertEqual(item["equipment"], "lab")

    def test_scoped_equipment_terms_and_aliases(self):
        config = replace(self.config, search=replace(self.config.search, term_aliases=(("vac", ("진공",)),)))
        app = ApiApplication(config)
        self.addCleanup(self.close_readers, app)
        for query, kind, expected in (("VAC는?", "document", "Loader-r2.md"),
                                      ("원점으로", "document", "Stage-r2.md"),
                                      ("CheckVacuum에서", "code", "Loader.cs")):
            request = dict(self.request, query=query, source_type=kind, top_k=1)
            data = app.dispatch("POST", "/v1/retrieve", request, self.mixed)[1]
            self.assertEqual([s["file_name"] for s in data["sources"]], [expected])
            self.assertEqual(data["query"], query)
        request = dict(self.request, source_type="all", query="E-024는?", top_k=2)
        data = app.dispatch("POST", "/v1/retrieve", request, self.mixed)[1]
        self.assertEqual({s["source_id"] for s in data["sources"]}, {"C1", "D1"})
        self.assertNotIn("E-0240", str(data))
        self.assertNotIn("hidden", str(data))
        request.update(query="E-024와 E-104", top_k=1)
        self.assertEqual(app.dispatch("POST", "/v1/retrieve", request, self.mixed)[1]["sources"], [])

    def test_unrelated_query_skips_model(self):
        for question in ("E-992", "냉각수 농도"):
            data = self.app.dispatch("POST", "/v1/answer", dict(question=question,
                                     source_type="document"), self.doc)[1]
            self.assertIn(data["finish_reason"], ("insufficient_evidence", "no_context"))
            self.assertEqual(data["sources"], [])
        self.llm.chat.assert_not_called()

    def test_answer_and_model_down(self):
        def ask():
            return self.app.dispatch("POST", "/v1/answer", dict(question="E-024는?",
                                     source_type="document", include_content=True), self.doc)[1]
        self.llm.chat.return_value = LlmResponse("기준은 500ms [S1]", "mock", "stop")
        data = ask()
        self.assertEqual(data["finish_reason"], "stop", data)
        self.assertNotIn("hidden", str(self.llm.chat.call_args))
        self.llm.chat.return_value = LlmResponse("900ms [S1]", "mock", "stop")
        data = ask()
        self.assertEqual(data["finish_reason"], "unsupported_claim")
        self.assertNotIn("900ms", data["answer"])
        self.llm.chat.side_effect = LlmError("private")
        data = ask()
        self.assertEqual(data["finish_reason"], "llm_unavailable")
        self.assertTrue(data["sources"])
        self.assertNotIn("private", str(data))


class EvidenceTests(unittest.TestCase):
    source = RagSource("S1", "id", 1., "a", "a", "/a", "", "", 0, 0,
                       "E-024 지연은 500ms 이상", "document", document_status="active",
                       revision="v1", document_id="a", is_latest=True)

    def test_citations_values_and_boundaries(self):
        for answer, reason in (("지연", "missing_citation"), ("지연 [S99]", "invalid_citation"),
                               ("지연 [S1] [S2", "invalid_citation"),
                               ("지연 [S1]\n추가", "missing_citation"),
                               ("E-0240 [S1]", "unsupported_claim"),
                               ("500psi [S1]", "unsupported_claim"),
                               ("500ms [S1]", "unsupported_claim"),
                               ("500초 [S1]", "unsupported_claim"),
                               ("500ms 초과 [S1]", "unsupported_claim"),
                               ("500ms 이상 [S1]", None)):
            with self.subTest(answer=answer):
                self.assertEqual(answer_issue(answer, "stop", (self.source,), strict=True), reason)
        self.assertEqual(answer_issue("[S1]", "length", (self.source,)), "length")

    def test_conflicting_context(self):
        for change in (dict(revision="new"), dict(is_latest=False), dict(document_status="obsolete")):
            self.assertEqual(context_issue((self.source, replace(self.source, **change))), "revision_conflict")
        self.assertEqual(context_issue((self.source, replace(self.source, code="지연은 800ms"))),
                         "conflicting_values")
