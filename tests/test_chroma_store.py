from __future__ import annotations

import gc
import shutil
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from app.config import ChromaConfig
from app.models.document_models import DocumentChunkMetadata
from app.vectorstore.chroma_store import (
    ChunkMetadata,
    PersistentChromaStore,
    VectorRecord,
    VectorStoreError,
)


class ChromaStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_path = Path(tempfile.mkdtemp(prefix="equipment-rag-chroma-"))
        self.config = ChromaConfig(
            path=self.temp_path / "chroma",
            collection_name="test_equipment_code",
        )
        self.stores: list[PersistentChromaStore] = []

    def tearDown(self) -> None:
        self._stop_chroma()
        shutil.rmtree(self.temp_path, ignore_errors=False)

    def _store(self, dimension: int = 3) -> PersistentChromaStore:
        store = PersistentChromaStore(self.config, dimension)
        self.stores.append(store)
        return store

    def _stop_chroma(self) -> None:
        systems = {
            store._client._system
            for store in self.stores
            if store._client is not None
        }
        for store in self.stores:
            store._collection = None
            store._client = None
        for system in systems:
            system.stop()

        if systems:
            from chromadb.api.client import SharedSystemClient

            SharedSystemClient.clear_system_cache()
        gc.collect()
        self.stores.clear()

    @staticmethod
    def _metadata(file_name: str, chunk_index: int = 0) -> ChunkMetadata:
        return ChunkMetadata(
            equipment="test-equipment",
            repository="sample-repository",
            project="SampleProject",
            file_name=file_name,
            file_path=f"C:/synthetic/{file_name}",
            relative_path=file_name,
            class_name=file_name.removesuffix(".cs"),
            method_name="Run",
            chunk_index=chunk_index,
            start_line=10 + chunk_index,
            end_line=20 + chunk_index,
            file_hash=f"hash-{file_name}",
            modified_time="2026-01-01T00:00:00Z",
        )

    def test_cold_document_delete_does_not_load_embedding_model(self):
        from dataclasses import replace
        from app.document_indexer import IncrementalDocumentIndexer
        from test_api import _config
        from test_document_indexer import FakeStore
        class UnavailableEmbedding:
            @property
            def dimension(self):
                raise AssertionError('embedding model must not load for deletion')
        config = _config(self.temp_path)
        config = replace(config, chromadb=self.config,
                         document=replace(config.document, collection_name=self.config.collection_name))
        store = self._store()
        store.upsert([VectorRecord('owned', 'text', [1., 0., 0.], self._metadata('owned.cs')),
                      VectorRecord('other', 'text', [1., 0., 0.], self._metadata('other.cs'))])
        indexer = IncrementalDocumentIndexer(config, embedding=UnavailableEmbedding(), lexical_store=FakeStore())
        indexer.delete_records(['owned'])
        self.assertEqual([r.id for r in store.get_by_ids(['owned', 'other'])], ['other'])
        # A maintenance handle must never bypass model dimension checks for future writes.
        self.assertIsNone(indexer._vector_store)
        with self.assertRaises(AssertionError):
            indexer._get_vector_store()

    def test_maintenance_open_never_creates_missing_collection(self):
        store = PersistentChromaStore(ChromaConfig(self.config.path, "missing"), None)
        self.stores.append(store)
        with self.assertRaisesRegex(VectorStoreError, "storage is missing"):
            store.delete_by_ids(['owned'])
        self.assertFalse(self.config.path.exists())
        original = self._store()
        original.open()
        with self.assertRaises(VectorStoreError):
            store.delete_by_ids(['owned'])
        self.assertEqual([c.name for c in original._client.list_collections()], [self.config.collection_name])

    def test_maintenance_handle_rejects_embedding_operations_even_after_open(self):
        self._store().open()
        store = PersistentChromaStore(self.config, None)
        self.stores.append(store)
        store.open()
        self.assertEqual(store.expected_dimension, 3)
        with self.assertRaisesRegex(VectorStoreError, 'Maintenance store'):
            store.upsert([VectorRecord('x', 'text', [1., 0., 0.], self._metadata('x.cs'))])
        with self.assertRaisesRegex(VectorStoreError, 'Maintenance store'):
            store.search([1., 0., 0.], 1)
        self.assertEqual(store.count(), 0)

    def test_maintenance_rejects_invalid_persisted_dimension(self):
        original = self._store()
        original.open()
        original._collection.modify(metadata={'embedding_dimension': True})
        store = PersistentChromaStore(self.config, None)
        self.stores.append(store)
        with self.assertRaisesRegex(VectorStoreError, 'valid embedding dimension'):
            store.delete_by_ids(['owned'])

    def test_upsert_search_and_persist_across_client_restart(self) -> None:
        store = self._store()
        inserted = store.upsert(
            [
                VectorRecord(
                    id="z-home",
                    document="public void HomeZAxis() { zAxis.MoveHome(); }",
                    embedding=[1.0, 0.0, 0.0],
                    metadata=self._metadata("ZAxis.cs"),
                ),
                VectorRecord(
                    id="press-reset",
                    document="public void ResetPressAlarm() { press.Alarm.Reset(); }",
                    embedding=[0.0, 1.0, 0.0],
                    metadata=self._metadata("Press.cs"),
                ),
            ]
        )

        self.assertEqual(inserted, 2)
        self.assertEqual(store.count(), 2)
        results = store.search(
            [1.0, 0.0, 0.0],
            5,
            where={"equipment": "test-equipment"},
        )
        self.assertEqual(results[0].id, "z-home")
        self.assertAlmostEqual(results[0].distance, 0.0, places=6)
        self.assertEqual(results[0].metadata.language, "csharp")
        self.assertEqual(results[0].metadata.start_line, 10)
        self.assertEqual(results[0].metadata.end_line, 20)
        exact_results = store.search(
            [0.0, 1.0, 0.0],
            5,
            where={"equipment": "test-equipment"},
            where_document={"$contains": "ResetPressAlarm"},
        )
        self.assertEqual([result.id for result in exact_results], ["press-reset"])

        store.upsert(
            [
                VectorRecord(
                    id="z-home",
                    document="public void HomeZAxis() { zAxis.Home(); }",
                    embedding=[1.0, 0.0, 0.0],
                    metadata=self._metadata("ZAxis.cs"),
                )
            ]
        )
        self.assertEqual(store.count(), 2)

        self._stop_chroma()
        restarted = self._store()
        self.assertEqual(restarted.count(), 2)
        self.assertIn("zAxis.Home", restarted.get_by_ids(["z-home"])[0].document)
        self.assertTrue((self.config.path / "chroma.sqlite3").is_file())

    def test_multiple_request_batches_with_real_chroma(self):
        store = self._store()
        store.open()
        records = [VectorRecord(str(i), f'text {i}', [1.,0.,0.], self._metadata('Batch.cs', i)) for i in range(5)]
        with patch.object(store._client, 'get_max_batch_size', return_value=2):
            self.assertEqual(store.upsert(records), 5)
            self.assertEqual(len(store.get_by_ids([r.id for r in records])), 5)
            self.assertEqual(store.delete_by_ids([r.id for r in records]), 5)
        self.assertEqual(store.count(), 0)


    def test_delete_by_id_and_file_path(self) -> None:
        store = self._store()
        store.upsert(
            [
                VectorRecord(
                    id="chunk-0",
                    document="first chunk",
                    embedding=[1.0, 0.0, 0.0],
                    metadata=self._metadata("Motion.cs", 0),
                ),
                VectorRecord(
                    id="chunk-1",
                    document="second chunk",
                    embedding=[0.9, 0.1, 0.0],
                    metadata=self._metadata("Motion.cs", 1),
                ),
                VectorRecord(
                    id="chunk-2",
                    document="other file",
                    embedding=[0.0, 1.0, 0.0],
                    metadata=self._metadata("Alarm.cs", 0),
                ),
            ]
        )

        self.assertEqual(store.delete_by_file_path("C:/synthetic/Motion.cs"), 2)
        self.assertEqual(store.count(), 1)
        self.assertEqual(store.delete_by_ids(["chunk-2", "missing"]), 1)
        self.assertEqual(store.count(), 0)
        self.assertEqual(store.search([1.0, 0.0, 0.0], 3), [])

    def test_scopes_file_deletion_by_equipment(self) -> None:
        store = self._store()
        shared_path = "C:/synthetic/Shared.cs"
        first_metadata = self._metadata("Shared.cs")
        second_metadata = ChunkMetadata(
            **{
                **first_metadata.to_chroma(),
                "equipment": "other-equipment",
            }
        )
        store.upsert(
            [
                VectorRecord("first", "first", [1.0, 0.0, 0.0], first_metadata),
                VectorRecord("second", "second", [0.0, 1.0, 0.0], second_metadata),
            ]
        )

        self.assertEqual(
            store.delete_by_file_path(
                shared_path,
                equipment="test-equipment",
            ),
            1,
        )
        self.assertEqual(store.count(), 1)
        self.assertEqual(store.delete_by_equipment("other-equipment"), 1)
        self.assertEqual(store.count(), 0)

    def test_rejects_invalid_dimensions_duplicates_and_collection_reuse(self) -> None:
        store = self._store()
        with self.assertRaisesRegex(VectorStoreError, "dimension mismatch"):
            store.search([1.0, 0.0], 1)

        record = VectorRecord(
            id="duplicate",
            document="sample",
            embedding=[1.0, 0.0, 0.0],
            metadata=self._metadata("Sample.cs"),
        )
        with self.assertRaisesRegex(VectorStoreError, "duplicate record id"):
            store.upsert([record, record])

        store.open()
        self._stop_chroma()
        incompatible = self._store(dimension=2)
        with self.assertRaisesRegex(VectorStoreError, "does not match"):
            incompatible.open()

    def test_vram_profile_restart_keeps_the_same_chroma_fts_and_document_ids(self):
        from app.api import ApiApplication
        from app.document_indexer import IncrementalDocumentIndexer
        from deploy import launcher, profiles
        from deploy.management import Management
        from test_document_indexer import FakeEmbedding

        root = self.temp_path
        (root / "config").mkdir()
        shutil.copy(launcher.SOURCE / "config/qwen27b-32k.example.yaml", root / "config/runtime.yaml")
        folder = root / "documents/02_Equipment"
        folder.mkdir(parents=True)
        (folder / "servo.md").write_text("AX12 servo motor", encoding="utf8")
        model = root / "models/KURE-Reranker-nano"
        model.mkdir(parents=True)
        for file in ("tokenizer.json", "config.json", "model.safetensors"):
            (model / file).write_bytes(b"fixture")

        snapshots = []
        for tier in (32, 12):
            launcher.configure(root)
            cfg = launcher.CFG
            self.assertEqual(cfg.embedding.vram_limit_mib, profiles.PRESETS[tier].limit)
            embed = FakeEmbedding()
            index = IncrementalDocumentIndexer(cfg, embedding=embed)
            store = index._get_vector_store()
            self.stores.append(store)
            app = ApiApplication(cfg, ingestion_root=root / "db/ingestion", ingestion_indexer=index,
                                 ingestion_key="x" * 32)
            console = Management(launcher, app)
            app.ingestion.start()
            try:
                report = console.sync(force=True)
                self.assertFalse(report["errors"], report)
                self.assertEqual(report["submitted"], int(tier == 32))
                self.assertEqual(len(embed.calls), int(tier == 32))
                docs = console.status()["documents"]
                vector = store.search([1.0, 0.0, 0.0], 1)[0]
                lexical = index._get_lexical_store().search("servo", 1)[0]
                self.assertEqual(vector.id, lexical.id)
                self.assertEqual(len(docs), 1)
                self.assertEqual(docs[0]["status"], "ready")
                snapshots.append((docs[0]["id"], docs[0]["version"], vector.id, vector.document))
                if tier == 32:
                    with patch("deploy.profiles.detect_gpu", return_value=None), patch("deploy.profiles._get", return_value={}):
                        info = console.request("profiles", {})
                    console.request("vram", {"settings": info["presets"][12]["settings"], "revision": info["revision"]})
                    with patch("deploy.profiles.detect_gpu", return_value=None):
                        console.process()
                    self.assertEqual(console.last_job["error"], "")
                    self.assertEqual(launcher.CFG.llm.context_tokens, 32768)
            finally:
                app.ingestion.close()
                self._stop_chroma()
        self.assertEqual(snapshots[0], snapshots[1])

    def test_reuses_store_with_document_metadata_codec(self) -> None:
        document_config = ChromaConfig(
            path=self.temp_path / "document-chroma",
            collection_name="document_chunks",
        )
        store = PersistentChromaStore(
            document_config,
            3,
            metadata_type=DocumentChunkMetadata,
        )
        self.stores.append(store)
        metadata = DocumentChunkMetadata(
            document_id="spec-001",
            source_path="Specs/Loader.docx",
            file_name="Loader.docx",
            file_extension=".docx",
            equipment="test-equipment",
            chunk_index=0,
            title="Loader Specification",
            revision="Rev.3",
            section="Loader Interlock",
            file_hash="file-hash",
            content_hash="content-hash",
            indexed_at="2026-08-24T00:00:00Z",
        )

        store.upsert([VectorRecord("doc-1", "vacuum interlock", [1, 0, 0], metadata)])
        result = store.search(
            [1, 0, 0],
            1,
            where={"document_status": "active"},
        )[0]

        self.assertIsInstance(result.metadata, DocumentChunkMetadata)
        self.assertEqual(result.metadata.revision, "Rev.3")
        self.assertEqual(
            store.delete_where({"document_id": "spec-001"}),
            1,
        )

    def test_document_metadata_accepts_records_before_cell_range(self) -> None:
        metadata = DocumentChunkMetadata(
            document_id="legacy-spec",
            source_path="Specs/Legacy.docx",
            file_name="Legacy.docx",
            file_extension=".docx",
            equipment="test-equipment",
            chunk_index=0,
        ).to_chroma()
        del metadata["cell_range"]

        restored = DocumentChunkMetadata.from_chroma(metadata)

        self.assertEqual(restored.cell_range, "")


if __name__ == "__main__":
    unittest.main()
