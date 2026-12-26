"""End-to-end generation publication with real SQLite/Chroma and fixed vectors."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from app import generations, snapshot
from app.config import ConfigError, load_config
from app.document_indexer import DocumentIndexerError, IncrementalDocumentIndexer
from app.ingestion import IngestionError, IngestionWorker
from app.integrity import IntegrityError
from test_document_indexer import FakeEmbedding


ROOT = Path(__file__).resolve().parents[1]
# Kill only a child building its own temporary generation.
CRASH = """
import os, sys
from app import generations
from app.config import load_config
from app.document_indexer import IncrementalDocumentIndexer
from app.retrieval.sqlite_fts import SQLiteFtsStore

class Embedding:
    dimension = 3
    def embed_documents(self, texts):
        return [[1., 0., 0.] for _ in texts]

def interrupt(*args, **kwargs):
    os._exit(73)

config = load_config(sys.argv[1], resolve_generation=False)
point = sys.argv[2]
if point == 'vector':
    SQLiteFtsStore.upsert = interrupt
elif point == 'fts':
    IncrementalDocumentIndexer._write_state = interrupt
elif point == 'publish':
    generations._write = interrupt
    generations.switch(config, sys.argv[3])
generations.build(config, 'document', embedding=Embedding())
"""


class GenerationTests(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = tmp / "lab"
        shutil.copytree(ROOT / "examples/r0", self.root, ignore=shutil.ignore_patterns(
            "models", "results", "state", "logs", "__pycache__"
        ))
        self.path = self.root / "config/hybrid.yaml"
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write("\ngeneration_root: ./generations\n")
        self.config = load_config(self.path, resolve_generation=False)
        self.docs = self.root / "docs"
        self.pointer = self.config.generation_root / "active.json"

    def build(self, kind="document"):
        return generations.build(self.config, kind, embedding=FakeEmbedding())["id"]

    def test_cold_snapshot_restore_requires_missing_root_and_matching_manifest(self):
        identity = self.build("all")
        generations.switch(self.config, identity)
        backup = self.root / "backup"
        with self.assertRaises(ConfigError):
            snapshot.backup(self.config, self.docs / "forbidden")
        report = snapshot.backup(self.config, backup)
        digest = report["manifest_sha256"]
        with self.assertRaisesRegex(IntegrityError, "overwrite"):
            snapshot.restore(self.config, backup, digest)
        self.config.generation_root.rename(self.root / "preserved")
        with self.assertRaisesRegex(IntegrityError, "manifest"):
            snapshot.restore(self.config, backup, "f"*64)
        seal = backup / identity / "sealed.json"
        original = seal.read_bytes()
        seal.write_bytes(original + b" ")
        with self.assertRaisesRegex(IntegrityError, "damaged"):
            snapshot.restore(self.config, backup, digest)
        self.assertFalse(self.config.generation_root.exists())
        seal.write_bytes(original)
        snapshot.restore(self.config, backup, digest)
        restored = load_config(self.path)
        self.assertEqual(restored.generation_id, identity)
        self.assertTrue(generations.verify(restored)["ok"])

    def test_cold_restore_does_not_activate_if_input_changed(self):
        generations.switch(self.config, self.build())
        destination = self.root / "backup"
        report = snapshot.backup(self.config, destination)
        self.config.generation_root.rename(self.root / "preserved")
        (self.docs / "Align-r2.md").write_text("new input")
        with self.assertRaises(IntegrityError):
            snapshot.restore(self.config, destination, report["manifest_sha256"])
        self.assertFalse(self.pointer.exists())

    def test_isolated_keys_and_single_owner_deletion(self):
        for file, project in (("a", "alpha"), ("b", "beta")):
            (self.docs / f"{file}.md").write_text(f"alarm {file}", encoding="utf-8")
            (self.docs / f"{file}.md.metadata.yaml").write_text(
                f"document_id: Shared\nproject: {project}", encoding="utf-8"
            )
        one = self.build("all")
        self.assertFalse(self.pointer.exists())
        generations.switch(self.config, one)
        original = load_config(self.path)
        report = generations.verify(original)
        self.assertTrue(report["ok"])
        self.assertEqual(report["stores"]["code"]["chunks"], 24)
        self.assertEqual(report["stores"]["document"]["chunks"], 12)
        (self.docs / "a.md").unlink()
        two = self.build("all")
        self.assertEqual(load_config(self.path).generation_id, one)
        generations.switch(self.config, two)
        selected = load_config(self.path)
        with closing(sqlite3.connect(selected.search.lexical_path)) as db:
            rows = db.execute("SELECT file_path FROM chunks_fts WHERE document_id='Shared'")
            self.assertEqual(rows.fetchall(), [("b.md",)])
        self.assertTrue(generations.verify(selected)["ok"])
        generations.switch(self.config, rollback=True)
        self.assertEqual(load_config(self.path), original)
        self.assertTrue(generations.verify(original, compare_sources=False)["ok"])
        self.assertFalse(generations.verify(original)["ok"])

    def test_ambiguous_latest_and_duplicate_revision_fail_before_sealing(self):
        for file, revision in (("a", "r1"), ("b", "r2")):
            (self.docs / f"{file}.md").write_text("alarm", encoding="utf-8")
            (self.docs / f"{file}.md.metadata.yaml").write_text(
                f"document_id: spec\nrevision: {revision}\n", encoding="utf-8"
            )
        with self.assertRaisesRegex(DocumentIndexerError, "ambiguous_revision"):
            self.build()
        old = self.docs / "a.md.metadata.yaml"
        old.write_text("document_id: spec\nrevision: r2\nis_latest: false", encoding="utf-8")
        with self.assertRaisesRegex(DocumentIndexerError, "ambiguous_revision"):
            self.build()
        self.assertFalse(list(self.config.generation_root.glob("*/sealed.json")))
        old.write_text("document_id: spec\nrevision: r1\nis_latest: false", encoding="utf-8")
        generations.switch(self.config, self.build())

    def test_fts_loss_and_wrong_content_reject_candidate(self):
        one = self.build()
        generations.switch(self.config, one)
        before = self.pointer.read_bytes()
        two = self.build()
        path = self.config.generation_root / two / "lexical.db"
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("UPDATE chunks_fts SET content='mismatch' WHERE rowid=1")
            db.execute("DELETE FROM chunks_fts WHERE rowid=2")
        snapshot = path.read_bytes()
        with self.assertRaisesRegex(IntegrityError, "fts_mismatch.*missing_fts"):
            generations.switch(self.config, two)
        self.assertEqual(path.read_bytes(), snapshot)
        self.assertEqual(before, self.pointer.read_bytes())
        self.assertEqual(load_config(self.path).generation_id, one)

    def test_same_count_vector_substitution_is_not_accepted(self):
        from chromadb import PersistentClient
        from chromadb.config import Settings

        identity = self.build()
        generations.switch(self.config, identity)
        active = load_config(self.path)
        client = PersistentClient(path=str(active.chromadb.path), settings=Settings(anonymized_telemetry=False))
        try:
            collection = client.get_collection(active.document.collection_name, embedding_function=None)
            row = collection.get(limit=1)
            collection.delete(ids=row["ids"])
            collection.upsert(ids=["wrong"], embeddings=[[1., 0., 0.]],
                              documents=row["documents"], metadatas=row["metadatas"])
        finally:
            client.close()
        report = generations.verify(active)
        self.assertFalse(report["ok"])
        self.assertEqual(report["counts"]["missing_vector"], 1)
        self.assertEqual(report["counts"]["orphan_vector"], 1)
        with self.assertRaises(IntegrityError):
            generations.switch(self.config, identity)

    def test_active_generation_cannot_be_reindexed_or_rebound(self):
        with self.assertRaises(ConfigError):
            load_config(self.path)
        generations.switch(self.config, self.build())
        active = load_config(self.path)
        with self.assertRaisesRegex(DocumentIndexerError, "read-only"):
            IncrementalDocumentIndexer(active, embedding=FakeEmbedding()).run()
        with self.assertRaises(IngestionError):
            IngestionWorker(active, self.root / "uploads")
        with self.assertRaises(ConfigError):
            replace(active, chromadb=replace(active.chromadb, path=self.root))
        with self.assertRaises(ConfigError):
            generations.switch(self.config, "../other")
        with self.assertRaisesRegex(ConfigError, "No previous"):
            generations.switch(self.config, rollback=True)
        state = next(active.chromadb.path.glob("document-index-state*.json"))
        data = json.loads(state.read_text(encoding="utf-8"))
        data["files"] = {}
        state.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "changed"):
            load_config(self.path)

    def test_abrupt_process_exit_keeps_previous_pointer(self):
        first = self.build()
        generations.switch(self.config, first)
        before = self.pointer.read_bytes()
        second = self.build()
        for point in ("vector", "fts", "publish"):
            with self.subTest(point=point):
                child = subprocess.run(
                    [sys.executable, "-c", CRASH, str(self.path), point, second],
                    cwd=ROOT, timeout=60, capture_output=True,
                )
                self.assertEqual(child.returncode, 73, child.stderr)
                self.assertEqual(before, self.pointer.read_bytes())
                self.assertTrue(generations.verify(load_config(self.path))["ok"])
        folders = [d for d in self.config.generation_root.iterdir()
                   if d.is_dir() and d.name not in {first, second}]
        self.assertEqual(len(folders), 2)
        for folder in folders:
            with self.assertRaises(ConfigError):
                generations.switch(self.config, folder.name)
        generations.switch(self.config, second)
        self.assertEqual(load_config(self.path).generation_id, second)
