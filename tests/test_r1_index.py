import codecs
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from app.api import ApiApplication, ApiRequestError
from app.cli import build_parser
from app.config import load_config
from app.document_indexer import DocumentIndexerError, IncrementalDocumentIndexer
from app.index_guard import marker
from app.parsers.document_parser import DocumentParseError, read_text_document
from app.parsers.document_scanner import DocumentScanner
from app.retrieval.document_retriever import DocumentRetrievalError, DocumentRetriever
from app.retrieval.sqlite_fts import LexicalStoreError, SQLiteFtsStore
from test_document_indexer import FakeEmbedding, FakeStore


class FolderWriteTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.docs = root / "docs"
        self.docs.mkdir()
        cfg = load_config(Path(__file__).parents[1] / "examples/r0/config/hybrid.yaml")
        self.config = replace(
            cfg, chromadb=replace(cfg.chromadb, path=root / "chroma"),
            document=replace(cfg.document, source_paths=(self.docs,)),
            search=replace(cfg.search, lexical_path=root / "fts.db"),
        )
        self.vectors, self.fts = FakeStore(), FakeStore()
        self.model = FakeEmbedding()
        self.pipeline = IncrementalDocumentIndexer(
            self.config, embedding=self.model, vector_store=self.vectors, lexical_store=self.fts
        )

    def add(self, name, identity="shared", project="A"):
        path = self.docs / name
        path.write_text("E-024 진공 점검", encoding="utf-8")
        (self.docs / (name + ".metadata.yaml")).write_text(
            f"document_id: {identity}\nproject: {project}\n", encoding="utf-8"
        )
        return path

    def snapshot(self):
        return (self.pipeline.state_path.read_bytes(), dict(self.vectors.records),
                dict(self.fts.records), len(self.model.calls))

    def test_conflict_before_any_write_including_unchanged_and_deleted_owner(self):
        first = self.add("first.md")
        self.pipeline.run()
        before = self.snapshot()
        self.add("second.md", "SHARED", "B")
        for remove in (False, True):
            if remove:
                first.unlink()
            for options in ({"dry_run": True}, {}, {"full_reindex": True}):
                with self.assertRaisesRegex(DocumentIndexerError, "first.md.*second.md"):
                    self.pipeline.run(**options)
                self.assertEqual(before, self.snapshot())
        self.assertEqual(self.vectors.delete_id_calls, [])

    def test_legacy_duplicate_state_survives_deletion_without_data_loss(self):
        self.add("original.md")
        self.pipeline.run()
        state = json.loads(self.pipeline.state_path.read_text(encoding="utf-8"))
        state["files"]["gone.md"] = state["files"]["original.md"]
        self.pipeline.state_path.write_text(json.dumps(state), encoding="utf-8")
        before = self.snapshot()
        with self.assertRaisesRegex(DocumentIndexerError, "gone.md"):
            self.pipeline.run()
        self.assertEqual(before, self.snapshot())

    def test_reserved_managed_key_and_all_preflight(self):
        self.add("a.md", "upload-" + "a" * 64)
        args = build_parser().parse_args(["index"])
        with patch("app.cli._load_command_config", return_value=self.config), \
                patch("app.cli.IncrementalSourceIndexer") as code:
            with self.assertRaisesRegex(DocumentIndexerError, "managed_id"):
                args.handler(args)
            code.assert_not_called()
        self.assertFalse(self.config.chromadb.path.exists())

    def test_partial_write_blocks_retry_and_retrieval(self):
        self.add("file.md")
        with patch.object(self.fts, "upsert", side_effect=LexicalStoreError("disk full")):
            with self.assertRaises(DocumentIndexerError):
                self.pipeline.run()
        self.assertTrue(marker(self.config, "document").is_file())
        with self.assertRaises(DocumentRetrievalError):
            DocumentRetriever(self.config).retrieve("alarm")
        api = ApiApplication(self.config, service_factory=lambda *_: object())
        for route, question in (("retrieve", "query"), ("answer", "question")):
            with self.assertRaises(ApiRequestError) as ctx:
                api.dispatch("POST", "/v1/" + route, {question: "alarm", "source_type": "document"})
            self.assertEqual(ctx.exception.status, 503)
        with self.assertRaisesRegex(DocumentIndexerError, "Cannot begin"):
            self.pipeline.run()

    def test_incremental_run_does_not_skip_erased_fts(self):
        self.add("manual.txt")
        fts = SQLiteFtsStore(self.config.search.lexical_path)
        self.addCleanup(fts.close)
        pipeline = IncrementalDocumentIndexer(
            self.config, embedding=self.model, vector_store=self.vectors, lexical_store=fts
        )
        self.assertEqual(pipeline.run().upserted_chunks, 1)
        self.assertEqual(fts.count(), 1)
        pipeline.run()
        before = self.snapshot()
        fts.delete_where({"source_type": "document"})
        with self.assertRaisesRegex(DocumentIndexerError, "Missing 1 document FTS"):
            pipeline.run()
        self.assertEqual(before, self.snapshot())
        self.assertEqual(fts.count(), 0)

    def test_bom_and_legacy_decoding(self):
        path = self.docs / "test.txt"
        for raw, encoding, expected in (
            ("진공 센서 점검".encode("cp949"), "auto", "진공 센서 점검"),
            ("진공A".encode("cp949"), "auto", "진공A"),
            ("한국어".encode("utf-8-sig"), "auto", "한국어"),
            (codecs.BOM_UTF16_BE + "진공".encode("utf-16-be"), "auto", "진공"),
            (codecs.BOM_UTF16_LE + "진공".encode("utf-16-le"), "auto", "진공"),
            ("센서".encode("utf-16-le"), "utf-16-le", "센서"),
        ):
            with self.subTest(raw=raw):
                path.write_bytes(raw)
                source = DocumentScanner(self.config.document).scan()[0]
                source = replace(source, metadata={"encoding": encoding})
                self.assertEqual(read_text_document(source), expected)
        for raw in (b"\xff", b"\xff\xfeA", b"\x00Z", b"\xef\xbb\xbf\xff"):
            path.write_bytes(raw)
            with self.assertRaises(DocumentParseError):
                read_text_document(DocumentScanner(self.config.document).scan()[0])

    def test_corrupt_or_inaccessible_input_preserves_previous_index(self):
        path = self.add("legacy.txt")
        path.write_bytes("진공 센서 점검".encode("cp949"))
        self.pipeline.run()
        self.assertIn("진공 센서 점검", next(iter(self.fts.records.values())).document)
        before = self.snapshot()
        path.write_bytes(b"")
        with self.assertRaisesRegex(DocumentIndexerError, "No extractable"):
            self.pipeline.run()
        path.write_bytes(b"\xff")
        with self.assertRaisesRegex(DocumentIndexerError, "legacy.txt"):
            self.pipeline.run()
        with patch("os.scandir", side_effect=PermissionError("denied")):
            with self.assertRaisesRegex(DocumentIndexerError, "scan"):
                self.pipeline.run()
        self.assertEqual(before, self.snapshot())
