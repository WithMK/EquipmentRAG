"""Synthetic identifiers only. These model assignments are not machine specifications."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from app.agent_context import Budget, select_context
from app.api import ApiApplication
from app.evidence import answer_issue
from app.knowledge import policy_warnings, preferences, rank_sources, requested_models
from app.quality_run import _LexicalService, run
from app.rag_service import RagService
from app.retrieval.terms import exact_hit, exact_terms
from examples.phase7.demo import (IDENTIFIERS, populate, load_config, SQLiteFtsStore, IncrementalDocumentIndexer,
                                  _UnusedEmbedding, _DiscardVectors)
from test_agent_context import document


class AxisPolicyTests(unittest.TestCase):
    def setUp(self):
        self.axis = replace(document("AX12 이송 모터"), domain="equipment", unit="AX12",
                            model_number="TK-A12", manufacturer="모의")
        self.near = replace(self.axis, unit="AX120", code="AX120 모터", model_number="TK-A12-P")
        self.manual = replace(self.axis, domain="reference", unit="", code="정격 토크 3 Nm", source_id="D2")
        self.identity = "AX12 모터 형번 알려줘"
        self.rating = "AX12 모터 정격 토크는?"

    def test_identifier_variants_and_similar_part_numbers(self):
        for spelling in ("AX12", "ax12", "AX-12", "Ax_12"):
            ids = exact_terms(spelling + "의 모터 형번")
            self.assertTrue(exact_hit(ids, "AX12에 장착"))
            for wrong in ("AX120", "AX012", "AX12B", "XAX12", "AX12-P", "AX12_1"):
                self.assertFalse(exact_hit(ids, wrong))
        self.assertEqual(requested_models("AX4R-022N-NNNN-FL의 형번"), {"AX4R-022N-NNNN-FL"})
        self.assertEqual(preferences("AX12 CheckVacuum 소스 코드 구현"), ("code", "equipment"))
        self.assertFalse(exact_hit(("CheckVacuum",), "checkvacuum"))

    def test_axis_is_not_a_catalog_model(self):
        wrong = replace(self.manual, model_number="TK-A12-P")
        wrong_vendor = replace(self.manual, manufacturer="타사")
        pool = [wrong, wrong_vendor, self.near, self.manual, self.axis]
        self.assertEqual(rank_sources(self.identity, pool), (self.axis,))
        self.assertEqual(rank_sources(self.rating, pool), (self.axis, self.manual))
        self.assertFalse(policy_warnings("AX12에 장착된 모터 형번", [self.axis]))
        self.assertEqual(policy_warnings(self.rating, [self.axis]), ["MATCHING_REFERENCE_MISSING"])
        self.assertEqual(policy_warnings(self.identity, [self.near]), ["INSTALLED_MODEL_UNCONFIRMED"])
        self.assertFalse(rank_sources("AX12 모터 TK-A12-P 사양", pool))
        self.assertFalse(rank_sources("AX12 모터 TK-123 형번", [replace(self.manual, model_number="TK-123")]))
        for manual in (replace(self.manual, project="other"), replace(self.manual, is_latest=False),
                       replace(self.manual, model_number="", code="TK-A12 및 TK-A12-P")):
            self.assertEqual(rank_sources(self.rating, [self.axis, manual]), (self.axis,))

    def test_ambiguity_and_unapproved_data_cannot_resolve_an_axis(self):
        for bad in (replace(self.axis, is_latest=False), replace(self.axis, document_status="review"),
                    replace(self.axis, revision=""), replace(self.axis, model_number=""),
                    replace(self.axis, domain="work"), replace(self.axis, code="AX12 및 AX120"),
                    self.near, self.manual):
            self.assertFalse(rank_sources(self.identity, [bad]), bad)
        for conflict in (replace(self.axis, model_number="TK-A12-P"), replace(self.axis, manufacturer="타사")):
            self.assertFalse(rank_sources(self.identity, [self.axis, conflict]))
        self.assertFalse(rank_sources("AX12와 AX120 모터 형번", [self.axis, self.near]))

    def test_conflicting_inline_label_cannot_override_an_axis_mapping(self):
        row = replace(self.axis, code="AX12\n형번: TK-A12-P")
        self.assertFalse(rank_sources(self.identity, [row]))

    def test_signal_values_cannot_be_borrowed_from_an_adjacent_row(self):
        data = document("DI_12 ON 50ms\nDI120 OFF 100ms")
        def check(text):
            return answer_issue(text + " [D1]", "stop", (data,), question="DI-12 상태")
        self.assertIsNone(check("DI12 ON 50ms"))
        for wrong in ("DI-12 OFF", "OFF", "DI12 100ms", "DI120 OFF", "DI12 ON 100ms"):
            self.assertEqual(check(wrong), "unsupported_claim")

    def test_catalog_cannot_replace_an_oversize_installation(self):
        large = replace(self.axis, code="AX12 " + "이송 " * 1000)
        query = "AX12 TK-A12 정격 토크"
        data, raw = select_context(query, [large, self.manual], Budget(max_chars=1000))
        self.assertEqual(data["status"], "INSUFFICIENT_EVIDENCE")
        self.assertFalse(raw or data["sources"] or data["retrieval_id"])

    def test_generated_answer_must_match_cited_axis_and_model(self):
        def check(body):
            return answer_issue(body, "stop", (self.axis,), question=self.identity)

        self.assertIsNone(check("AX12 모터 형번 TK-A12 [D1]"))
        for body in ("AX120 모터 형번 TK-A12 [D1]", "AX12 모터 형번 TK-A12-P [D1]"):
            self.assertTrue(check(body), body)
        self.assertTrue(answer_issue("3 Nm [D2]", "stop", (self.axis, self.manual), question=self.rating))


class AxisSearchTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "lab"
        self.cfg = load_config(populate(root, identifiers=True))
        store = SQLiteFtsStore(self.cfg.search.lexical_path)
        try:
            IncrementalDocumentIndexer(self.cfg, embedding=_UnusedEmbedding(), vector_store=_DiscardVectors(),
                                       lexical_store=store).run()
        finally:
            store.close()
        reader = _LexicalService(self.cfg, source_type="document")
        self.addCleanup(reader._lexical_store.close)
        self.api = ApiApplication(self.cfg, service_factory=lambda *_: reader)

    def ask(self, query, **opts):
        payload = dict(query=query, source_type="document", top_k=5)
        return self.api.dispatch("POST", "/v1/context", {**payload, **opts})[1]

    def test_identity_and_unrelated_axis_with_zero_matches(self):
        for ident in ("AX12", "ax12", "Ax-12", "AX_12", "AX12에 장착된"):
            data = self.ask(ident + " 모터 형번 알려줘")
            self.assertEqual(data["status"], "SUCCESS", ident)
            self.assertFalse(data["policy"]["warnings"])
            self.assertEqual([(s.get("unit"), s.get("model_number"), s.get("revision")) for s in data["sources"]],
                             [("AX12", "TK-A12", "v2.9")])
        for ident in ("AX99", "ax99", "AX-99", "AX012"):
            data = self.ask(ident + " 모터 형번 알려줘")
            self.assertFalse(data["sources"] or data["retrieval_id"])
            self.assertNotEqual(data["status"], "SUCCESS")
        data = self.ask("tk-a12 정격 토크")
        self.assertEqual(data["status"], "SUCCESS")
        self.assertEqual({s["model_number"] for s in data["sources"]}, {"TK-A12"})

    def test_spec_followup_respects_filters_and_budget(self):
        query = "AX17 모터 정격 토크는?"
        data = self.ask(query)
        self.assertEqual([s["domain"] for s in data["sources"]], ["equipment", "reference"])
        self.assertFalse(data["policy"]["warnings"])
        for opts in (dict(max_sources=1), dict(filters={"document": {"domain": "equipment"}}),
                     dict(filters={"document": {"unit": "AX17"}})):
            data = self.ask(query, **opts)
            self.assertEqual([s["domain"] for s in data["sources"]], ["equipment"])
            self.assertEqual(data["policy"]["warnings"], ["MATCHING_REFERENCE_MISSING"])
        self.assertFalse(self.ask(query, filters={"document": {"project": "elsewhere"}})["sources"])
        self.assertEqual(self.ask("AX18 모터 정격 토크")["policy"]["warnings"], ["MATCHING_REFERENCE_MISSING"])

    def test_identifier_dataset(self):
        data = run(self.cfg, IDENTIFIERS, modes=("lexical",))["profiles"]["lexical"]
        self.assertFalse(data["metrics"]["failed_ids"], data["cases"])

    def test_signal_coverage_and_verification(self):
        for opts in (dict(top_k=1), dict(max_sources=1)):
            result = self.ask("DI12와 DO12", **opts)
            self.assertEqual(result["status"], "INSUFFICIENT_EVIDENCE")
            self.assertFalse(result["sources"] or result["retrieval_id"])
        result = self.ask("di-12 입력")
        def check(answer):
            return self.api.dispatch("POST", "/v1/verify-evidence",
                {"retrieval_id": result["retrieval_id"], "answer": answer})[1]["status"]
        self.assertEqual(check("DI12 입력 ON [S1]"), "PASS")
        for tag in ("DO12", "DI120", "DI012"):
            self.assertNotEqual(check(tag + " 입력 ON [S1]"), "PASS")
            self.assertTrue(answer_issue(tag + " ON [D1]", "stop", (document("DI12 ON"),), question="DI12"))

    def test_history_requires_explicit_request_and_cannot_be_verified_as_current(self):
        filters = {"document": {"document_id": "drive-AX12", "revision": "v2.8"}}
        current = self.ask("AX12 모터 형번", filters=filters)
        self.assertEqual(current["status"], "REVISION_CONFLICT")
        old = self.ask("AX12 모터 형번", filters=filters, history=True)
        self.assertEqual(old["status"], "HISTORICAL_REFERENCE")
        self.assertEqual(old["sources"][0]["model_number"], "TK-A12-P")
        checked = self.api.dispatch("POST", "/v1/verify-evidence", {
            "retrieval_id": old["retrieval_id"], "answer": "AX12 형번 TK-A12-P [S1]"})[1]
        self.assertEqual(checked["status"], "HOLD")

    def test_verifier_requires_the_actual_axis(self):
        data = self.ask("ax12 모터 형번")
        def verify(answer):
            return self.api.dispatch("POST", "/v1/verify-evidence",
                                     {"retrieval_id": data["retrieval_id"], "answer": answer})[1]["status"]
        self.assertEqual(verify("AX12 모터 형번 TK-A12 [S1]"), "PASS")
        self.assertNotEqual(verify("AX120 모터 형번 TK-A12-P [S1]"), "PASS")

    def test_model_conflict_is_checked_before_top_k_and_generation(self):
        client = Mock()
        service = RagService(self.cfg, source_type="document", llm_client=client)
        self.addCleanup(service._lexical_store.close)
        source = replace(document("AX12 모터"), domain="equipment", unit="AX12", model_number="TK-A12")
        with patch.object(service, "_persistent_hybrid_sources",
                          return_value=[source, replace(source, model_number="TK-A12-P")]), \
                patch.object(service._search, "search", return_value=[]):
            reply = service.ask("AX12 모터 형번", top_k=1)
        self.assertFalse(reply.sources)
        client.chat.assert_not_called()
