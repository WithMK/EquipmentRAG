"""Verify drafts using the selected originals and the current reader only."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from app.agent_context import EvidenceCache
from app.agent_verification import verify_answer
from app.api import ApiApplication, ApiRequestError
from test_agent_context import document
from test_api import _config, _source

ROUTE = "/v1/verify-evidence"
SAMPLE = "E-024 진공 감지 대기시간은 500ms 이하로 설정한다.\n\n자동 운전 중 변경 금지."


class VerificationTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.reader = Mock()
        self.app = ApiApplication(_config(root), service_factory=lambda *_: self.reader)
        self.doc = replace(document(SAMPLE), revision="r2")
        self.data = self.search(self.doc)

    def search(self, *items, query="E-024"):
        self.reader.retrieve.return_value = tuple(items)
        data = self.app.dispatch("POST", "/v1/context", {"query": query})[1]
        self.assertEqual(data["status"], "SUCCESS")
        return data

    def check(self, answer, status="PASS", issue=None, *, data=None):
        payload = {"retrieval_id": (data or self.data)["retrieval_id"], "answer": answer}
        result = self.app.dispatch("POST", ROUTE, payload)[1]
        self.assertEqual(result["status"], status, result)
        self.assertEqual(result["method"], "rules")
        if issue:
            self.assertIn(issue, [item["code"] for item in result["issues"]], result)
        if status == "PASS":
            self.assertEqual(result["issues"], [])
        self.assertNotIn("answer", result)
        self.assertNotIn("sources", result)
        self.reader.ask.assert_not_called()
        return result

    def error(self, status, **fields):
        payload = {"retrieval_id": self.data["retrieval_id"], "answer": "E-024 [D1]", **fields}
        with self.assertRaises(ApiRequestError) as error:
            self.app.dispatch("POST", ROUTE, payload)
        self.assertEqual(error.exception.status, status)

    def test_example_and_full_evidence_id(self):
        ref = self.data["sources"][0]["evidence_id"]
        for answer in ("진공 감지 대기시간은 500ms 이하입니다. [D1]",
                       f"E-024 대기시간은 ≤ 500 ms [{ref}]",
                       "E-024 대기시간은 최대 500ms [D1].",
                       "E-024 기준은 <=500ms [D1]\n\n자동 운전 중 변경 금지 [D1]"):
            with self.subTest(answer=answer):
                self.assertEqual(self.check(answer)["evidence_ids"], [ref])
        self.reader.retrieve.assert_called_once()

    def test_values_units_boundaries_and_alarms(self):
        for claim, reason in (("800ms 이하", "VALUE_MISMATCH"), ("500초 이하", "UNIT_MISMATCH"),
                              ("500 이하", "UNIT_MISMATCH"), ("500ms 이상", "CONDITION_MISMATCH"),
                              ("500ms 미만", "CONDITION_MISMATCH"), ("500ms", "CONDITION_MISMATCH"),
                              ("E-0240", "ALARM_MISMATCH"), ("3회 재시도", "VALUE_MISMATCH"),
                              ("500ms 초과", "CONDITION_MISMATCH")):
            with self.subTest(claim=claim):
                self.check(claim + " [D1]", "REJECT", reason)
        self.check(">=500ms 이하 [D1]", "HOLD", "AMBIGUOUS_CONDITION")

    def test_metric_print_variants_and_signed_decimals(self):
        data = self.search(document("E-024 높이는 -0.15 μm 이상이다."))
        for valid in ("높이는 -0.15 µm 이상 [D1]", "높이는 >=-0.15μm [D1]"):
            self.check(valid, data=data)
        self.check("높이는 0.15 μm 이상 [D1]", "REJECT", "VALUE_MISMATCH", data=data)
        self.check("높이는 -0.15 mm 이상 [D1]", "REJECT", "UNIT_MISMATCH", data=data)
        data = self.search(document("E-024 속도는 15mm/s 미만"))
        self.check("속도는 15mm/s 미만 [D1]", data=data)
        self.check("속도는 15mm 미만 [D1]", "REJECT", "UNIT_MISMATCH", data=data)

    def test_ids_and_operating_state(self):
        code = replace(_source(), code="CheckVacuum() DI_VALVE X0.1 AX03 ON")
        data = self.search(code, query="CheckVacuum")
        self.check("CheckVacuum() DI_VALVE X0.1 AX03 ON [C1]", data=data)
        for wrong in ("DI_VALVE_1", "X0.10", "AX04", "CheckVacuumExtra()", "Reset()"):
            self.check(wrong + " [C1]", "REJECT", "IDENTIFIER_MISMATCH", data=data)
        self.check("X0.1 OFF [C1]", "HOLD", "UNSUPPORTED_CLAIM", data=data)

    def test_unknown_or_incomplete_citations(self):
        for line, reason in (("500ms 이하", "MISSING_CITATION"), ("500ms 이하 [D7]", "INVALID_CITATION"),
                             ("[D1]", "MISSING_CLAIM"), ("500ms 이하 [D1] [D2", "INVALID_CITATION"),
                             ("주장 [D1] 다른 주장", "INVALID_CITATION"), ("500ms 이하 [d1]", "INVALID_CITATION")):
            with self.subTest(line=line):
                result = self.check("E-024 [D1]\n" + line, "REJECT", reason)
                self.assertEqual(result["issues"][0]["line"], 2)

    def test_no_guessing_from_weak_overlap(self):
        self.check("E-024 자동 재기동 [D1]", "HOLD", "UNSUPPORTED_CLAIM")
        self.check("E-024 대기시간은 500ms 이하입니다. 자동 재기동합니다. [D1]", "HOLD", "SPLIT_CLAIM")
        self.check("정상 [D1]", "HOLD", "UNSUPPORTED_CLAIM")

    def test_source_binding_and_question_coverage(self):
        other = replace(self.doc, code="E-104 흡착 지연은 800ms 이하", document_id="other", source_id="D2")
        data = self.search(self.doc, other, query="E-024와 E-104")
        self.check("E-024 500ms 이하 [D1]\nE-104 800ms 이하 [D2]", data=data)
        self.check("E-024 500ms 이하 [D1]", "HOLD", "QUESTION_MISMATCH", data=data)
        self.check("E-024 800ms 이하 [D1] [D2]", "REJECT", "VALUE_MISMATCH", data=data)
        self.check("E-104 800ms 이하 [D1]\nE-024 500ms 이하 [D2]", "REJECT", "ALARM_MISMATCH", data=data)

    def test_query_method_cannot_be_satisfied_by_the_alarm_alone(self):
        code = replace(_source(), code='CheckVacuum() { Alarm("E-024"); }')
        data = self.search(self.doc, code, query="E-024 CheckVacuum")
        self.check("E-024 500ms 이하 [D1]", "HOLD", "QUESTION_MISMATCH", data=data)
        self.check("E-024 500ms 이하 [D1]\nCheckVacuum() [C1]", data=data)

    def test_cannot_borrow_a_limit_from_a_different_row(self):
        data = self.search(document("E-024 진공 지연은 500ms 이하\nE-104 배출 대기는 800ms 이하"))
        self.check("E-024 진공 지연은 500ms 이하 [D1]", data=data)
        self.check("E-024 진공 지연은 800ms 이하 [D1]", "HOLD", "UNSUPPORTED_CLAIM", data=data)

    def test_same_line_alarm_and_io_swaps(self):
        data = self.search(document("E-024 500ms 이하, E-104 800ms 이하"))
        self.check("E-024 800ms 이하 [D1]", "HOLD", "UNSUPPORTED_CLAIM", data=data)
        data = self.search(document("E-024\nDI_01 ON\nDI_02 OFF"))
        self.check("DI_01 ON [D1]", data=data)
        self.check("DI_01 OFF [D1]", "HOLD", "UNSUPPORTED_CLAIM", data=data)

    def test_adjacent_operator_tolerances_and_grouped_numbers(self):
        data = self.search(document("E-024 wait<=1,500ms"))
        self.check("wait<=1500ms [D1]", data=data)
        self.check("wait>1500ms [D1]", "REJECT", "CONDITION_MISMATCH", data=data)
        self.check("500ms [D1]", "REJECT", "VALUE_MISMATCH", data=data)
        data = self.search(document("E-024 허용차 ±50µm"))
        self.check("허용차 ±50μm [D1]", data=data)
        self.check("허용차 50μm [D1]", "REJECT", "VALUE_MISMATCH", data=data)

    def test_revision_and_stale_document(self):
        self.check("E-024 개정 r2 [D1]")
        self.check("E-024 r1 [D1]", "REJECT", "REVISION_MISMATCH")
        entry = self.app._evidence.entries[self.data["retrieval_id"]]
        entry.sources["D1"] = replace(self.doc, is_latest=False)
        self.check("E-024 [D1]", "HOLD", "REVISION_CONFLICT")

    def test_cross_search_label_and_original_before_compression(self):
        first = self.data["sources"][0]["evidence_id"]
        second = self.search(document("E-024 지연은 800ms\n\n부록 그림 참고"))
        self.assertNotIn("부록", second["sources"][0]["text"])
        self.check("부록 그림 참고 [D1]", data=second)
        self.check(f"E-024 [{first}]", "REJECT", "INVALID_CITATION", data=second)
        self.check("800ms [D1]", "REJECT", "VALUE_MISMATCH")

    def test_expiry_and_publication_during_verification(self):
        def publish(*args):
            result = verify_answer(*args)
            with self.app._request_lock:
                pass
            return result
        with patch("app.api.verify_answer", side_effect=publish):
            self.error(404)
        self.app._evidence = EvidenceCache(ttl=0)
        self.data = self.search(self.doc)
        self.error(404)

    def test_reject_injected_sources_question_and_oversized_draft(self):
        for fields in ({"sources": []}, {"query": "other"}, {"scope": None}, {"answer": ""},
                       {"answer": "x"*16001}, {"answer": "a\n"*65+"x"}, {"answer": "x [D1]"*129},
                       {"answer": 42}, {"retrieval_id": None}):
            with self.subTest(fields=list(fields)):
                self.error(400, **fields)
        self.error(404, retrieval_id="invalid")
