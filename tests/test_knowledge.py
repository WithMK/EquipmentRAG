"""Phase 6: classification, edition switching and deterministic domain routing."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from app.api import ApiRequestError, build_json_filters
from app.config import load_config
from app.document_indexer import DocumentIndexerError, IncrementalDocumentIndexer
from app.evidence import answer_issue
from app.knowledge import document_metadata, policy_warnings, rank_sources, requested_models
from app.parsers.document_scanner import DocumentScanner
from app.retrieval.sqlite_fts import SQLiteFtsStore
from test_agent_context import document
from test_api import _source
from test_document_indexer import FakeEmbedding, FakeStore


class FolderDomainTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.docs = self.root / "docs"
        self.docs.mkdir()
        cfg = load_config(Path(__file__).parents[1] / "examples/r0/config/hybrid.yaml")
        self.config = replace(
            cfg, chromadb=replace(cfg.chromadb, path=self.root / "chroma"),
            document=replace(cfg.document, source_paths=(self.docs,)),
            search=replace(cfg.search, lexical_path=self.root / "fts.db"))
        self.store = FakeStore()
        self.fts = SQLiteFtsStore(self.config.search.lexical_path)
        self.pipeline = IncrementalDocumentIndexer(self.config, embedding=FakeEmbedding(),
                                                   vector_store=self.store, lexical_store=self.fts)
        self.addCleanup(self.pipeline.close)

    def add(self, name, text="Loader 정렬", sidecar=""):
        path = self.docs / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(text, encoding="utf-8")
        meta = Path(str(path) + ".metadata.yaml")
        if sidecar:
            meta.write_text(sidecar, encoding="utf-8")
        return meta

    def test_domains_are_from_the_first_folder(self):
        self.add("01_Work/sub/02_Equipment/report.md", "발신자: 김담당\n발신일: 2026-12-10\nLoader",
                 "document_type: mail\ndomain: reference\n")
        self.add("02_Equipment/sub/align.md", "유닛: Loader\nLoader")
        self.add("03_Reference/parts/motor.md", "형번: TK-A12\n제조사: Lab\nLoader")
        self.add("elsewhere/01_Work/other.md")
        self.pipeline.run()
        by_name = {r.metadata.file_name: r.metadata for r in self.store.records.values()}
        mail = by_name["report.md"]
        self.assertEqual((mail.domain, mail.author, mail.created_date, mail.document_type),
                         ("work", "김담당", "2026-12-10", "mail"))
        self.assertEqual(by_name["align.md"].unit, "Loader")
        self.assertEqual(by_name["other.md"].domain, "")
        self.assertEqual(by_name["motor.md"].manufacturer, "Lab")
        model, = self.fts.search("Loader", 2, filters={"domain": "reference", "model_number": "TK-A12"})
        self.assertEqual(model.metadata.file_name, "motor.md")
        self.assertFalse(self.fts.search("Loader", 5, filters={"domain": "work", "manufacturer": "Lab"}))
        self.assertNotIn("domain", by_name["other.md"].to_chroma())

    def test_multiple_roots_and_ambiguous_labels(self):
        self.add("01_Work/nested/a.md")
        self.add("other/03_Reference/unit/b.md", "형번: TK-A12\n형번: TK-A120")
        roots = tuple(self.docs / d for d in ("01_Work", "other"))
        items = DocumentScanner(replace(self.config.document, source_paths=roots)).scan()
        self.assertEqual({s.metadata["domain"] for s in items}, {"work", "reference"})
        self.assertFalse(any(s.metadata.get("model_number") for s in items))
        self.assertEqual(document_metadata("equipment", "spec_v3.0.md", b"", {})["document_status"], "review")

    def test_flip_current_revision_without_moving_or_overwriting_files(self):
        v2 = self.add("02_Equipment/Sequence_v2.9.md", sidecar="document_status: active\n")
        v3 = self.add("02_Equipment/Sequence_v3.0.md")
        self.pipeline.run()
        self.assertEqual(len(self.store.records), 2)
        active = {"domain": "equipment", "document_status": "active", "is_latest": True}
        old, = self.fts.search("Loader", 10, filters=active)
        self.assertEqual(old.metadata.revision, "v2.9")
        v3.write_text("document_status: active\n")
        with self.assertRaisesRegex(DocumentIndexerError, "ambiguous_revision"):
            self.pipeline.run()
        self.assertEqual(self.fts.search("Loader", 10, filters=active), [old])
        v2.write_text("document_status: obsolete\nis_latest: false\n")
        self.pipeline.run()
        latest, = self.fts.search("Loader", 10, filters=active)
        self.assertEqual(latest.metadata.revision, "v3.0")
        self.assertEqual(latest.metadata.document_id, old.metadata.document_id)
        previous, = self.fts.search("Loader", 10, filters={"document_id": old.metadata.document_id, "revision": "v2.9"})
        self.assertEqual(previous.metadata.document_status, "obsolete")
        self.assertEqual(len(self.store.records), 2)

    def test_invalid_filter_is_not_ignored(self):
        with self.assertRaises(ApiRequestError):
            build_json_filters({"document": {"domain": "code"}}, "document", self.config)


class OrderingTests(unittest.TestCase):
    def setUp(self):
        self.work = replace(document("PreAlign 변경 요청 협의 삭제 사유 설비 모터"), domain="work",
                            source_id="D1", created_date="2026-12-21")
        self.equip = replace(self.work, domain="equipment", source_id="D2", model_number="TK-A12",
                             code="PreAlign 설비 모터 정렬 기준 시퀀스 이송 변경")
        self.ref = replace(self.work, domain="reference", source_id="D3", model_number="TK-A12",
                           code="모터 정격 토크 사양")
        self.code = replace(_source(), code="PreAlign 진공 감지 실패 SW 구현")
        self.corpus = (self.ref, self.code, self.equip, self.work)

    def test_domain_priority_mixed_questions_and_neutral_fallback(self):
        for question, order in (
            ("PreAlign 공급 이송 순서", ["equipment"]),
            ("PreAlign 삭제 사유", ["work", "equipment"]),
            ("장착된 모터 정격 토크", ["equipment", "reference"]),
            ("진공 실패 SW 구현과 설비 시퀀스", ["code", "equipment"]),
            ("PreAlign 협의 내용이 구현에 반영됐나?", ["work", "equipment", "code"]),
            ("전 개정 대비 변경 내역", ["equipment", "work"]),
        ):
            with self.subTest(question=question):
                results = rank_sources(question, self.corpus)
                self.assertEqual([s.domain for s in results][:len(order)], order)
        self.assertEqual(rank_sources("중립 질문", self.corpus), self.corpus)

    def test_explicit_model_and_installed_model_do_not_match_options(self):
        wrong = replace(self.ref, model_number="TK-A12-P", code="TK-A12-P 모터 토크")
        self.assertEqual(rank_sources("TK-A12 토크", (wrong, self.ref)), (self.ref,))
        self.assertFalse(rank_sources("TK-A12 토크", (wrong,)))
        query = "장착된 모터 정격 토크"
        self.assertNotIn(wrong, rank_sources(query, (wrong, self.equip, self.ref)))
        self.assertEqual(policy_warnings(query, [self.equip]), ["MATCHING_REFERENCE_MISSING"])
        self.assertFalse(policy_warnings(query, [self.equip, self.ref]))
        self.assertEqual(policy_warnings(query, [self.ref]), ["INSTALLED_MODEL_UNCONFIRMED"])
        other = replace(self.equip, model_number="TK-A12-P")
        self.assertNotIn(self.ref, rank_sources(query, (other, self.ref, self.equip)))
        vendor = replace(self.equip, manufacturer="A")
        unrelated = replace(self.ref, manufacturer="B")
        self.assertNotIn(unrelated, rank_sources(query, (unrelated, vendor)))
        self.assertEqual(policy_warnings(query, [vendor, unrelated]), ["MATCHING_REFERENCE_MISSING"])
        self.assertEqual(requested_models("VC25MX2와 AX4R-022N-NNNN-FL. Rev2.8 E-731 LK-G35의 사양"),
                         {"VC25MX2", "AX4R-022N-NNNN-FL", "LK-G35"})

    def test_answer_requires_citing_both_installation_and_manual(self):
        query = "장착된 모터 정격 토크"
        self.assertEqual(answer_issue("토크 [D3]", "stop", self.corpus, question=query),
                         "installed_model_unconfirmed")
        self.assertIsNone(answer_issue("모터 [D2] 토크 [D3]", "stop", self.corpus, question=query))

    def test_event_date_breaks_ties_without_dropping_the_original(self):
        past = replace(self.work, source_id="D4", created_date="2025-01-01")
        self.assertEqual(rank_sources("변경 요청 메일", (past, self.work)), (self.work, past))

    def test_deployment_requires_approved_scope(self):
        self.assertEqual(policy_warnings("실제 SW 구현", [self.code]), ["DEPLOYMENT_UNCONFIRMED"])
        self.assertEqual(policy_warnings("실제 SW 구현", [self.code], "build-3"), ["DEPLOYMENT_UNCONFIRMED"])
        self.assertFalse(policy_warnings("실제 SW 구현", [self.code], "build-3", "a"*40))
        self.assertEqual(policy_warnings("현장 Git은?", [self.code]), ["DEPLOYMENT_UNCONFIRMED"])
        self.assertEqual(policy_warnings("커밋 " + "a"*40, [self.code], "build-3", "b"*40),
                         ["COMMIT_UNCONFIRMED"])
