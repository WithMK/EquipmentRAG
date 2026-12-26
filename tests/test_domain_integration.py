"""Synthetic trimming questions over real Chroma, FTS, REST and MCP, offline."""
import asyncio
import json
from dataclasses import replace
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

from app import generations
from app.api import ApiApplication, ApiRequestError
from app.config import load_config
from app.embedding.embedding_service import LocalEmbeddingService
from app.evaluation import EvaluationError
from app.quality_run import run as evaluate_quality
from app.rag_service import RagService
from test_document_indexer import FakeEmbedding
from test_mcp_server import exercise_client, HAS_MCP
import test_read_access


class DomainIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory())) / "lab"
        for folder in ("code", "config", "docs/01_Work/team", "docs/02_Equipment", "docs/03_Reference"):
            (root / folder).mkdir(parents=True)
        (root / "code/Loader.cs").write_text(
            "namespace Lab;\npublic class PreAlign\n{\n"
            "    public bool CheckVacuum(bool value)\n    {\n"
            "        // E-731 진공 감지 실패 협의 반영\n        return value;\n    }\n}\n", encoding="utf8")

        def add(name, body, hints):
            path = root / "docs" / (name + ".md")
            path.write_text(body, encoding="utf8")
            Path(str(path) + ".metadata.yaml").write_text("project: lab\n" + hints, encoding="utf8")

        add("01_Work/team/decision", "발신자: 모의담당\n보고일: 2026-12-01\n"
            "PreAlign 협의 결과 PreHeating 삭제 사유는 히팅 통합. 변경 요청 진공 감지 실패 E-731 합의",
            "revision: note\ndocument_type: meeting\n")
        for version, status, count in (("v2.8", "obsolete", "old"), ("v2.9", "active", "current"),
                                       ("v3.0", "review", "draft")):
            add("02_Equipment/Sequence_" + version,
                f"PreAlign 4분할 제품 4개 동시 공급, Table로 1개씩 이송. 시퀀스 개정 변경 {count}\n"
                "PreHeating 삭제 진공 감지 실패 E-731 반영", "document_id: seq\ndocument_status: " + status + "\n")
        add("02_Equipment/Motor", "유닛: AX12\n형번: TK-A12\n설비 장착된 모터 사양",
            "revision: r3\ndocument_status: active\n")
        for model in ("TK-A12", "TK-A12-P"):
            add("03_Reference/" + model, f"제조사: 모의\n형번: {model}\n모터 정격 토크 자료",
                "revision: ref\n")
        path = root / "config/hybrid.yaml"
        shutil.copyfile(Path(__file__).parents[1] / "examples/r0/config/hybrid.yaml", path)
        with path.open("a", encoding="utf8") as stream:
            stream.write("\ngeneration_root: ./generations\n")
        config = load_config(path, resolve_generation=False)
        generation = generations.build(config, "all", embedding=FakeEmbedding())["id"]
        generations.switch(config, generation)
        cls.local = load_config(path)
        with path.open("a", encoding="utf8") as stream:
            stream.write(f"""
read_access:
  - token_env: DOMAIN_USER
    equipment: lab
    project: lab
    repository: code
    software_build: fixture-1
    source_commit: "{'a'*40}"
    generation: "{generation}"
""")
        cls.secure = load_config(path)
        cls.enterClassContext(patch.dict(os.environ, DOMAIN_USER="z"*32))
        cls.enterClassContext(patch.object(LocalEmbeddingService, "dimension", 3))
        cls.enterClassContext(patch.object(LocalEmbeddingService, "embed_query", return_value=[1., 0., 0.]))

    def setUp(self):
        self.llm = Mock()
        self.auth = "Bearer " + "z"*32
        self.app = self.make(self.secure)

    def make(self, config):
        app = ApiApplication(config, service_factory=lambda cfg, kind:
                             RagService(cfg, source_type=kind, llm_client=self.llm))
        self.addCleanup(test_read_access.ReaderTests.close_readers, app)
        return app

    def search(self, query, **extra):
        data = self.app.dispatch("POST", "/v1/context", dict(query=query, **extra), self.auth)[1]
        self.assertEqual(data["status"], "SUCCESS", data)
        return data

    def test_protected_evaluation_compares_modes_on_one_generation(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "questions.jsonl"
        cases = [
            dict(id="q1", query="PreAlign 이송", source_type="document",
                 filters={"document": {"domain": "equipment", "document_id": "seq"}},
                 expected=[dict(domain="equipment", revision="v2.9", contains="Table로 1개씩")]),
            dict(id="q2", query="실제 SW CheckVacuum", source_type="code",
                 expected=[dict(domain="code", method_name="CheckVacuum")]),
            dict(id="q3", query="PreAlign 협의 내용이 구현에 반영됐나?",
                 expected=[dict(domain="work"), dict(domain="equipment"), dict(domain="code")]),
        ]
        path.write_text("\n".join(map(json.dumps, cases)), encoding="utf8")
        cfg = replace(self.secure, search=replace(self.secure.search, reranker_model_path=path.parent))
        modes = ("lexical", "semantic", "hybrid", "reranked")
        with patch("app.quality_run.LocalCrossEncoderReranker.score",
                   side_effect=lambda q, texts: [1.] * len(texts)) as rerank:
            report = evaluate_quality(cfg, path, modes=modes, reader_env="DOMAIN_USER")
        self.assertTrue(rerank.called)
        self.assertNotIn(self.auth[7:], json.dumps(report))
        self.assertEqual(report["generation"], cfg.generation_id)
        for mode in modes:
            profile = report["profiles"][mode]
            self.assertEqual(profile["search"]["reranker_enabled"], mode == "reranked")
            self.assertFalse(profile["metrics"]["failed_ids"], (mode, profile["cases"]))

    def test_quality_does_not_bypass_reader_or_implicitly_generate(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "questions.jsonl"
        case = dict(id="q1", query="PreAlign", source_type="document", expected=[dict(domain="equipment")])
        path.write_text(json.dumps(case), encoding="utf8")
        with self.assertRaises(EvaluationError):
            evaluate_quality(self.secure, path)
        with patch("app.quality_run.create_llm_client") as factory:
            with self.assertRaises(EvaluationError):
                evaluate_quality(self.secure, path, reader_env="DOMAIN_USER", answers=True)
            factory.assert_not_called()
        for changes in (dict(status="HISTORICAL_REFERENCE", filters={"document": {"document_id": "seq",
                                                                                "revision": "v2.8"}}),
                        dict(filters={"document": {"project": "other"}})):
            path.write_text(json.dumps({**case, **changes}), encoding="utf8")
            with self.assertRaises(EvaluationError):
                evaluate_quality(self.secure, path, reader_env="DOMAIN_USER")

    def test_representative_questions(self):
        for question, domains in (
            ("4분할 제품을 PreAlign에서 Table로 몇 개씩 이송하나?", ["equipment"]),
            ("PreHeating을 왜 삭제했나?", ["work", "equipment"]),
            ("현재 장착된 모터의 허용 토크는 얼마인가?", ["equipment", "reference"]),
            ("진공 감지 실패 시 실제 SW는 어떻게 처리하나?", ["code", "equipment"]),
            ("협력업체와 합의한 사항이 반영됐나?", ["work", "equipment", "code"]),
            ("전 개정 대비 무엇이 바뀌었나?", ["equipment", "work"]),
        ):
            with self.subTest(question=question):
                data = self.search(question, top_k=len(domains), max_sources=len(domains))
                self.assertEqual([s["domain"] for s in data["sources"]], domains)
                self.assertFalse(data["policy"]["warnings"])
                for source in data["sources"]:
                    if source["domain"] == "work":
                        self.assertEqual(source["created_date"], "2026-12-01")
                    elif source["domain"] == "equipment" and source["document_id"] == "seq":
                        self.assertEqual(source["revision"], "v2.9")
                        self.assertIn("4개 동시 공급, Table로 1개씩 이송", source["text"])
                    elif source["domain"] == "reference":
                        self.assertEqual(source["model_number"], "TK-A12")
                    elif source["domain"] == "code":
                        self.assertIn("CheckVacuum", source["code"])
                self.assertNotIn("TK-A12-P", str(data))
                self.assertNotIn("draft", str(data))
                self.assertNotIn("old", str(data))
                self.assertNotIn("01_Work", str(data))
        self.llm.chat.assert_not_called()

    def test_scoped_axis_installation_and_manual_on_both_backends(self):
        for mode in ("semantic", "hybrid"):
            self.app = self.make(replace(self.secure, search=replace(self.secure.search, mode=mode)))
            with self.subTest(mode=mode):
                model = self.search("ax12 모터 형번", source_type="document", top_k=4)
                self.assertEqual([s["unit"] for s in model["sources"]], ["AX12"])
                rating = self.search("AX-12 정격 토크", top_k=4)
                self.assertEqual([s["domain"] for s in rating["sources"]], ["equipment", "reference"])
                self.assertEqual({s["model_number"] for s in rating["sources"]}, {"TK-A12"})
                self.assertFalse(rating["policy"]["warnings"])
                filtered = self.search("AX12 정격 토크", filters={"document": {"domain": "equipment"}})
                self.assertEqual(filtered["policy"]["warnings"], ["MATCHING_REFERENCE_MISSING"])
                self.assertEqual([s["domain"] for s in filtered["sources"]], ["equipment"])
                self.assertNotIn("TK-A12-P", str(rating))
        self.llm.chat.assert_not_called()

    def test_filter_metadata_and_replay_across_both_backends(self):
        for mode in ("semantic", "hybrid"):
            self.app = self.make(replace(self.secure, search=replace(self.secure.search, mode=mode)))
            filters = {"document": {"domain": "reference", "manufacturer": "모의", "model_number": "TK-A12"}}
            data = self.search("TK-A12 토크", source_type="document", filters=filters)
            hit, = data["sources"]
            self.assertEqual(hit["model_number"], "TK-A12")
            ref = {"evidence_id": hit["evidence_id"]}
            self.assertEqual(self.app.dispatch("POST", "/v1/evidence", ref, self.auth)[1]["source"]["domain"],
                             "reference")
        work = self.search("삭제 사유", source_type="document", filters={"document": {"domain": "work"}})
        self.assertEqual(work["sources"][0]["author"], "모의담당")
        self.assertEqual(work["sources"][0]["document_type"], "meeting")

    def test_local_history_is_explicit_and_never_verified_as_current(self):
        app = self.make(self.local)
        req = dict(query="PreAlign 이송", source_type="document", history=True)
        with self.assertRaises(ApiRequestError):
            app.dispatch("POST", "/v1/context", req)
        for revision, state in (("v2.8", "obsolete"), ("v3.0", "review")):
            req["filters"] = {"document": {"document_id": "seq", "revision": revision}}
            with self.assertRaises(ApiRequestError) as denied:
                self.app.dispatch("POST", "/v1/context", req, self.auth)
            self.assertEqual(denied.exception.status, 403)
            held = app.dispatch("POST", "/v1/context", dict(req, history=False))[1]
            self.assertEqual(held["status"], "REVISION_CONFLICT")
            data = app.dispatch("POST", "/v1/context", req)[1]
            self.assertEqual(data["status"], "HISTORICAL_REFERENCE")
            self.assertEqual(data["sources"][0]["document_status"], state)
            checked = app.dispatch("POST", "/v1/verify-evidence",
                                   dict(retrieval_id=data["retrieval_id"], answer="PreAlign [S1]"))[1]
            self.assertEqual(checked["status"], "HOLD")

    def test_build_binding_is_scoped_and_not_inferred_from_git(self):
        query = "실제 SW 진공 감지 실패"
        data = self.search(query, source_type="code")
        self.assertEqual(data["scope"]["source_commit"], "a"*40)
        app = self.make(self.local)
        local = app.dispatch("POST", "/v1/context", dict(query=query, source_type="code"))[1]
        self.assertIn("DEPLOYMENT_UNCONFIRMED", local["policy"]["warnings"])
        search = app.dispatch("POST", "/v1/retrieve", dict(query=query, source_type="code"))[1]
        self.assertEqual(search["policy"], local["policy"])
        draft = dict(retrieval_id=local["retrieval_id"], answer="CheckVacuum() [S1]")
        self.assertEqual(app.dispatch("POST", "/v1/verify-evidence", draft)[1]["status"], "HOLD")
        result = app.dispatch("POST", "/v1/answer", dict(question=query, source_type="code"))[1]
        self.assertEqual(result["finish_reason"], "deployment_unconfirmed")
        self.llm.chat.assert_not_called()

    @unittest.skipUnless(HAS_MCP, "Optional MCP dependencies")
    def test_stdio_search_and_verification(self):
        _, _, data, detail, _, valid, invalid = asyncio.run(exercise_client(
            self.app, key=self.auth[7:], query="PreAlign 협의 내용이 구현에 반영됐나?",
            draft="PreAlign [D1]", wrong="PreAlign 999ms [D1]"))
        self.assertEqual([s["domain"] for s in data["sources"][:3]], ["work", "equipment", "code"])
        self.assertEqual(detail["source"]["domain"], "work")
        self.assertEqual(valid["status"], "PASS", valid)
        self.assertEqual(invalid["status"], "REJECT")
