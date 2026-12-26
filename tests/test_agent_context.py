"""Agent contracts and quality checks without any network model downloads."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from app.agent_context import Budget, EvidenceCache, context_size, select_context
from app.api import ApiApplication, ApiRequestError
from app.rag_service import _select_sources
from test_api import _config, _source

TEXT = """Document: Loader
Section: Setup

센서 점검 항목은 E-104 진공 흡착이다.

조명의 설치 위치는 설계 도면 참고.

주의 전원 인가 전 확인

예외 적용 금지

Table:
| 항목 | 값 |
| A | B |"""


def document(text=TEXT):
    return replace(_source(), code=text, source_id="D1", record_id="doc1",
                   source_type="document", file_name="Loader.md", relative_path="D:/docs/Loader.md",
                   document_id="loader", document_status="active", is_latest=True, revision="2",
                   section="Setup", start_line=0, end_line=0, class_name="", method_name="")


class SelectionTests(unittest.TestCase):
    def test_real_chunk_format_and_duplicate_suppression(self):
        doc = document()
        copy = replace(doc, record_id="second", source_id="D2")
        data, raw = select_context("E-104는?", [doc, copy], Budget())
        self.assertEqual(list(raw), ["D1"])
        source, = data["sources"]
        self.assertIn("E-104", source["text"])
        for part in ("Document:", "Section:", "주의", "예외", "| A | B |"):
            self.assertIn(part, source["text"])
        self.assertNotIn("조명의", source["text"])
        self.assertTrue(source["compressed"])
        self.assertLess(data["stats"]["returned_chars"], data["stats"]["selected_original_chars"])
        self.assertEqual(raw["D1"].code, TEXT)
        self.assertNotIn("D:/", str(source))
        self.assertEqual(source["section"], "Setup")

    def test_no_partial_code_fences_or_page(self):
        for source in (_source(), document(TEXT + "\n\n```\nint x;\n```"),
                       replace(document(), file_name="lab.pdf", page=3)):
            result, _ = select_context("진공", [source], Budget())
            self.assertFalse(result["sources"][0]["compressed"])
        result, _ = select_context("진공", [document()], Budget(compression=False))
        self.assertEqual(result["sources"][0]["text"], TEXT)

    def test_conflicts_are_checked_before_budget(self):
        item = document("지연은 500ms 이상")
        for change, status in ((dict(code="지연은 600ms 이상"), "VALUE_CONFLICT"),
                               (dict(revision="r9"), "REVISION_CONFLICT")):
            result, raw = select_context("지연", [item, replace(item, **change)], Budget(max_sources=1))
            self.assertEqual(result["status"], status)
            self.assertFalse(raw or result["sources"])

    def test_distinct_and_unspecified_units(self):
        from app.evidence import context_issue
        a = replace(document("지연은 500ms 이상"), unit="Align")
        b = replace(a, unit="AlignFine", code="지연은 700ms 이상", document_id="other", source_id="D2")
        self.assertEqual(context_issue([a, b]), "conflicting_values")  # legacy route
        self.assertEqual(select_context("지연", [a, b], Budget())[0]["status"], "SUCCESS")
        for other in ("", "Align", "align"):
            second = replace(b, unit=other)
            for pair in ([a, second], [second, a]):
                self.assertEqual(select_context("지연", pair, Budget())[0]["status"], "VALUE_CONFLICT")

    def test_identifier_priority_and_whole_chunk_budget(self):
        generic = replace(_source(), code="OtherCheckVacuum()", method_name="OtherCheckVacuum", source_id="C2")
        data, raw = select_context("CheckVacuum에서", [generic, _source()], Budget())
        self.assertEqual(list(raw), ["C1"])
        self.assertEqual(data["sources"][0]["code"], _source().code)
        self.assertFalse(select_context("CheckVacuum", [generic], Budget())[1])
        data, _ = select_context("진공", [document()], Budget(max_chars=5))
        self.assertFalse(data["sources"])

    def test_compression_keeps_limits_and_unrelated_records_are_separate(self):
        source = document(TEXT + "\n\n응답시간 500ms")
        other = replace(source, code=source.code.replace("조명의", "설비의"), source_id="D2")
        result, raw = select_context("진공", [source, other], Budget())
        self.assertEqual(len(raw), 2)
        self.assertIn("500ms", result["sources"][0]["text"])

    def test_mixed_source_and_alarm_coverage(self):
        first = replace(_source(), code="E-104")
        other = replace(first, code="E-104 alternate", source_id="C2")
        items = [first, other, document()]
        data, _ = select_context("E-104", items, Budget(max_sources=2))
        self.assertEqual([s["source_id"] for s in data["sources"]], ["C1", "D1"])
        third = replace(first, source_id="C3", code="E-024")
        data, _ = select_context("E-104와 E-024", items + [third], Budget(max_sources=2))
        self.assertEqual([s["source_id"] for s in data["sources"]], ["C1", "C3"])
        for query in ("E-104와 E-024", "E-1040"):
            data, raw = select_context(query, items + [third], Budget(max_sources=1))
            self.assertEqual(data["status"], "INSUFFICIENT_EVIDENCE")
            self.assertFalse(raw or data["sources"])

    def test_budget_includes_metadata(self):
        full, _ = select_context("진공", [document()], Budget())
        size = len(json.dumps(full["sources"], ensure_ascii=False, separators=(",", ":")))
        self.assertEqual(full["stats"]["context_chars"], size)
        for budget in (Budget(max_chars=size-1), Budget(max_tokens=full["stats"]["estimated_tokens"]-1)):
            result, raw = select_context("진공", [document()], budget)
            self.assertFalse(raw or result["sources"])
            self.assertEqual(result["status"], "INSUFFICIENT_EVIDENCE")

    def test_one_counter_request_counts_the_complete_wire_array(self):
        docs = [replace(document('진공 "센서" \\ 줄바꿈\n\t🚦'), source_id=f"D{i}", file_name=f"{i}.md")
                for i in range(8)]
        counter = Mock(return_value=4000)
        data, originals = select_context("진공", docs, Budget(), token_counter=counter)
        self.assertEqual(len(originals), 8)
        wire = json.dumps(data["sources"], ensure_ascii=False, separators=(",", ":"))
        counter.assert_called_once_with(wire)
        stats = data["stats"]
        self.assertEqual(stats["model_tokens"], 4000)
        self.assertEqual((stats["context_chars"], stats["estimated_tokens"]), context_size(data["sources"]))
        self.assertEqual(stats["context_chars"], len(wire))

    def test_exact_budget_replans_whole_sources_and_does_not_keep_provisional_drops(self):
        docs = [replace(document("진공 센서"), source_id=f"D{i}", file_name=f"{i}.md") for i in range(3)]
        drops = {}
        calls = []

        def counter(wire):
            ids = [v["source_id"] for v in json.loads(wire)]
            calls.append(ids)
            return sum(4001 if label == "D0" else 2000 for label in ids)

        data, originals = select_context("진공", docs, Budget(max_sources=2), token_counter=counter,
                                         drop_reasons=drops)
        self.assertEqual(calls[0], ["D0", "D1"])
        self.assertEqual(calls[-1], ["D1", "D2"])
        self.assertEqual(list(originals), ["D1", "D2"])
        self.assertEqual(data["stats"]["model_tokens"], 4000)
        self.assertEqual(drops, {"D0": "token_limit"})

    def test_estimate_does_not_override_an_exact_counter_or_split_signal_pairs(self):
        docs = [document("DI_12 진공 감지"), replace(document("DO12 출력"), source_id="D2", file_name="Out.md")]
        query = "DI12와 DO12 비교"
        def count(wire):
            return len(json.loads(wire))

        data, sources = select_context(query, docs, Budget(max_tokens=2), token_counter=count)
        self.assertEqual(len(sources), 2)
        self.assertGreater(data["stats"]["estimated_tokens"], 2)
        self.assertEqual(data["stats"]["model_tokens"], 2)
        for limit in (1, 4000):
            counter = Mock(side_effect=lambda wire: len(json.loads(wire)) * limit)
            data, sources = select_context(query, docs, Budget(max_tokens=limit), token_counter=counter)
            self.assertEqual(data["status"], "INSUFFICIENT_EVIDENCE")
            self.assertFalse(sources or data["retrieval_id"])
            self.assertEqual(data["stats"]["model_tokens"], 0)
            self.assertEqual(counter.call_count, 2)

    def test_preserve_r3_fts_evidence_after_selection(self):
        # Exercise the existing, unmodified R0 fixture and evaluator with R3 terms.
        from examples.r0.fts_baseline import _FtsOnly, run
        retrieve = _FtsOnly.retrieve
        historical = {}

        def selected(reader, query, *, top_k, filters):
            candidates = retrieve(reader, query, top_k=top_k, filters=filters)
            ranked = _select_sources(query, candidates, top_k, mixed=reader.source_type == "all")
            result, originals = select_context(query, ranked, Budget())
            if top_k == 5 and getattr(filters, "revision", None) == "r1":
                historical[filters.unit] = result["status"]
                self.assertFalse(originals)
            return tuple(originals.values())

        with patch.object(_FtsOnly, "retrieve", selected):
            report = run(equipment_terms=True)[5]
        self.assertEqual(report["case_count"], 26)
        # Two legacy queries deliberately request obsolete revisions. The agent
        # must abstain instead of treating them as current evidence.
        self.assertEqual(historical, {"Loader": "REVISION_CONFLICT", "Align": "REVISION_CONFLICT"})
        self.assertEqual(report["expected_count"] - len(historical), 32)
        self.assertGreaterEqual(report["matched_count"], 31)
        self.assertEqual(report["mixed_complete_rate"], 1.)
        self.assertLessEqual(set(report["missed_ids"]), {"lab-11", "lab-25", "lab-26"})
        self.assertTrue({"lab-25", "lab-26"} <= set(report["missed_ids"]))


class ContextApiTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.service = Mock()
        self.service.retrieve.return_value = (document(),)
        self.app = ApiApplication(_config(root), service_factory=lambda *_: self.service)

    def search(self, **options):
        return self.app.dispatch("POST", "/v1/context", dict(query="진공", **options))[1]

    def read(self, data, label=None):
        evidence_id = data["sources"][0]["evidence_id"] if not label else data["retrieval_id"] + "." + label
        return self.app.dispatch("POST", "/v1/evidence", dict(evidence_id=evidence_id))[1]

    def test_labels_are_request_local_and_old_route_is_unchanged(self):
        one = self.search(top_k=20, max_sources=2)
        self.assertEqual(self.service.retrieve.call_args.kwargs["top_k"], 20)
        self.service.retrieve.return_value = (document("진공 second"),)
        two = self.search()
        self.assertNotEqual(one["retrieval_id"], two["retrieval_id"])
        self.assertEqual(self.read(one)["source"]["text"], TEXT)
        self.assertEqual(self.read(two)["source"]["text"], "진공 second")
        with self.assertRaises(ApiRequestError):
            self.read(two, "D2")
        old = self.app.dispatch("POST", "/v1/retrieve", dict(query="진공"))[1]
        self.assertNotIn("text", old["sources"][0])
        self.assertNotIn("retrieval_id", old)
        self.service.ask.assert_not_called()

    def test_empty_and_unknown_fields(self):
        self.service.retrieve.return_value = ()
        empty = self.search()
        self.assertEqual(empty["status"], "NO_EVIDENCE")
        self.assertIsNone(empty["retrieval_id"])
        for option in (dict(max_sources=0), dict(compression=1), dict(max_tokens=True),
                       dict(max_chars=200001), dict(top_k=101), dict(include_content=True)):
            with self.subTest(option=option), self.assertRaises(ApiRequestError):
                self.search(**option)
        with self.assertRaises(ApiRequestError):
            self.app.dispatch("POST", "/v1/retrieve", dict(query="abc", compression=True))

    def test_expiry_eviction_and_publication(self):
        self.app._evidence = EvidenceCache(capacity=1)
        one, two = self.search(), self.search()
        with self.assertRaises(ApiRequestError):
            self.read(one)
        with self.app._request_lock:
            pass
        with self.assertRaises(ApiRequestError):
            self.read(two)
        self.app._evidence = EvidenceCache(ttl=0)
        with self.assertRaises(ApiRequestError):
            self.read(self.search())
