"""Offline R0 inventory and retrieval gates."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from app.baseline import BaselineError, build_baseline, save_baseline
from app.cli import build_parser
from app.config import load_config
from examples.r0.fts_baseline import run


LAB = Path(__file__).resolve().parents[1] / "examples/r0"
CONFIG = LAB / "config/hybrid.yaml"


class BaselineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.docs = self.root / "docs"
        self.docs.mkdir()
        self.code = self.root / "code"
        self.code.mkdir()
        base = load_config(CONFIG)
        self.config = replace(
            base,
            source=replace(base.source, path=self.code),
            document=replace(base.document, source_paths=(self.docs,)),
            embedding=replace(base.embedding, model_path=self.root / "model"),
            chromadb=replace(base.chromadb, path=self.root / "state/chroma"),
            search=replace(base.search, lexical_path=self.root / "state/fts.db"),
            llm=replace(base.llm, base_url="http://secret.local"),
        )

    def test_read_only_collision_matches_physical_key_across_projects(self):
        for name, identity in (("a", "shared"), ("b", "SHARED"), ("c", "Shared")):
            (self.docs / f"{name}.md").write_text("private body", encoding="utf-8")
            equipment = "other" if name == "c" else "LAB"
            (self.docs / f"{name}.md.metadata.yaml").write_text(
                f"project: {name}\ndocument_id: {identity}\nequipment: {equipment}\n",
                encoding="utf-8",
            )
        state = self.root / "state"
        state.mkdir()
        (state / "fts.db").write_bytes(b"do not open")
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        report = build_baseline(self.config)
        self.assertEqual(report["collisions"], [
            {"reason": "chunk_key", "paths": ["a.md", "b.md"]}
        ])
        self.assertNotIn("secret.local", json.dumps(report))
        self.assertNotIn("private body", json.dumps(report))
        args = build_parser().parse_args(["baseline", "--json"])
        with patch("app.cli._load_command_config", return_value=self.config), patch("builtins.print"):
            self.assertEqual(args.handler(args), 1)
        self.assertFalse(self.config.chromadb.path.exists())
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})

    def test_fingerprints_change_with_sidecar_code_model_and_questions(self):
        doc = self.docs / "a.md"
        doc.write_text("sample", encoding="utf-8")
        self.config.embedding.model_path.mkdir()
        weights = self.config.embedding.model_path / "sample.bin"
        weights.write_bytes(b"abc")
        dataset = self.root / "questions.jsonl"
        row = {"id": "q", "query": "original", "expected": [{"file_name": "a.md"}]}
        dataset.write_text(json.dumps(row), encoding="utf-8")

        def snapshot():
            return build_baseline(self.config, dataset=dataset, hash_models=True)

        first = snapshot()
        self.assertEqual(first, snapshot())
        (self.docs / "a.md.metadata.yaml").write_text("revision: r2", encoding="utf-8")
        second = snapshot()
        self.assertNotEqual(first["inventory_sha256"], second["inventory_sha256"])
        (self.code / "Line.cs").write_text("class Line {}", encoding="utf-8")
        weights.write_bytes(b"xyz")
        dataset.write_text(json.dumps(dict(row, query="changed")), encoding="utf-8")
        third = snapshot()
        for key in ("inventory_sha256", "embedding", "dataset"):
            self.assertNotEqual(second[key], third[key])
        self.assertEqual(second["settings_sha256"], third["settings_sha256"])

    def test_incomplete_scan_and_disabled_document_scope(self):
        def denied(*args, **kwargs):
            kwargs["onerror"](PermissionError("denied"))
            return iter(())

        for kind in ("code", "document"):
            with self.subTest(kind=kind), patch("os.walk", side_effect=denied):
                with self.assertRaisesRegex(BaselineError, "Unable to scan"):
                    build_baseline(self.config, source_type=kind)
        disabled = replace(self.config, document=replace(self.config.document, enabled=False))
        self.assertFalse(build_baseline(disabled)["document_enabled"])
        with self.assertRaises(BaselineError):
            build_baseline(disabled, source_type="document")

    def test_reject_invalid_metadata_and_filters(self):
        (self.docs / "a.md").touch()
        (self.docs / "a.md.metadata.yaml").write_text("is_latest: 123", encoding="utf-8")
        with self.assertRaises(BaselineError):
            build_baseline(self.config)
        dataset = self.root / "q.jsonl"
        dataset.write_text(json.dumps({
            "id": "q", "query": "test", "filters": {"invalid": {}},
            "expected": [{"file_name": "Line.cs"}],
        }), encoding="utf-8")
        with self.assertRaises(BaselineError):
            build_baseline(self.config, source_type="code", dataset=dataset)

    def test_new_reports_only_and_protected_paths(self):
        for path in (self.docs, self.code, self.config.chromadb.path, self.config.embedding.model_path):
            with self.assertRaises(BaselineError):
                save_baseline(self.config, path / "result.json", {})
        output = self.root / "reports/r0.json"
        save_baseline(self.config, output, {"ok": True})
        with self.assertRaises(BaselineError):
            save_baseline(self.config, output, {})
        self.assertEqual(json.loads(output.read_text(encoding="utf-8")), {"ok": True})

    def test_reproduce_fts_only_fixture(self):
        inputs = build_baseline(load_config(CONFIG), dataset=LAB / "cases.jsonl")
        self.assertEqual(inputs["counts"], {"code": 8, "document": 10})
        self.assertEqual(inputs["collisions"], [])
        results = run()
        self.assertEqual(results[5]["dataset_sha256"], inputs["dataset"]["sha256"])
        self.assertEqual(results[5]["expected_count"], 34)
        self.assertEqual(results[5]["case_count"], 26)
        self.assertEqual(results[5]["matched_count"], 28)
        self.assertEqual(results[5]["missed_ids"], [
            "lab-02", "lab-08", "lab-11", "lab-14", "lab-20", "lab-23",
        ])
        self.assertEqual(results[1]["by_source_type"]["all"]["complete_rate"], 0)
        self.assertEqual(results[5]["by_source_type"]["all"]["complete_rate"], 1)
        self.assertEqual(results[1]["complete_rate"], 12 / 26)
        self.assertEqual(len(results[1]["partial_ids"]), 8)
        self.assertEqual(results[3]["complete_rate"], 20 / 26)
