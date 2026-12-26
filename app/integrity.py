"""Offline folder index audit. Only open disposable copies with database clients."""

from collections import Counter
from contextlib import closing
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
from tempfile import TemporaryDirectory

from app import document_indexer, indexer
from app.baseline import _digest
from app.config import AppConfig
from app.index_guard import marker
from app.models.document_models import DocumentChunkMetadata
from app.ownership import conflicts, legacy_key, publication_key
from app.parsers.document_parser import build_normalized_document
from app.retrieval.sqlite_fts import SQLiteFtsStore
from app.vectorstore.chroma_store import ChunkMetadata, VectorRecord


class IntegrityError(RuntimeError):
    pass


def kinds_for(config, source_type):
    if source_type not in ("code", "document", "all"):
        raise IntegrityError("Invalid source type")
    if source_type == "document" and not (config.document and config.document.enabled):
        raise IntegrityError("Document indexing is disabled")
    if source_type != "all":
        return (source_type,)
    if config.generation_sources:
        return config.generation_sources
    return ("code", "document") if config.document and config.document.enabled else ("code",)


def _expected(config, kind, compare_sources, issue):
    doc = kind == "document"
    pipeline = (document_indexer.IncrementalDocumentIndexer(config) if doc
                else indexer.IncrementalSourceIndexer(config))
    state, exists = pipeline._load_state()
    if not exists:
        raise IntegrityError(f"Missing {kind} state")
    if marker(config, kind).exists():
        issue("incomplete_write", kind)
    fingerprint = (document_indexer._settings_fingerprint(config, config.document) if doc
                   else indexer._settings_fingerprint(config))
    if fingerprint != state.settings_fingerprint:
        issue("settings_changed", kind)
    current = {}
    if compare_sources:
        sources = pipeline._scanner.scan()
        current = {s.relative_path: s for s in sources}
        if len(sources) != len(current):
            issue("duplicate_path", kind)
        if doc:
            for conflict in conflicts(sources, config.equipment.name,
                                      versioned=bool(config.generation_root)):
                issue(conflict["reason"], str(conflict["paths"]))
        for path in sorted(current.keys() ^ state.files.keys()):
            issue("source_set_changed", path)
    expected = {}
    for path, entry in state.files.items():
        source = current.get(path)
        if source:
            if (source.state_hash != entry.state_hash if doc else source.file_hash != entry.file_hash):
                issue("source_changed", path)
            if doc:
                parsed = build_normalized_document(source, [])
                edition = replace(parsed, equipment=parsed.equipment or config.equipment.name,
                                  project=parsed.project or source.root_name)
        for ordinal, key in enumerate(entry.chunk_ids):
            if key in expected:
                issue("duplicate_owner", key)
            if source:
                if not doc:
                    computed = indexer._chunk_id(config.equipment.name, path, ordinal)
                elif config.generation_root or source.metadata.get("domain"):
                    computed = publication_key(edition, ordinal)
                else:
                    computed = legacy_key(edition.equipment, edition.document_id, ordinal)
                if key != computed:
                    issue("state_key_mismatch", key)
            expected[key] = (path, ordinal, source.file_hash if source else None)
    return expected, _digest(state.to_dict())


def _copy_database(path: Path, target: Path) -> None:
    # Copy the WAL as well. SQLite may write shared-memory files even on a read.
    shutil.copyfile(path, target)
    wal = Path(str(path) + "-wal")
    if wal.is_file():
        shutil.copyfile(wal, str(target) + "-wal")


def _rows(client, config, kind):
    doc = kind == "document"
    name = config.document.collection_name if doc else config.chromadb.collection_name
    collection = client.get_collection(name, embedding_function=None)
    codec = DocumentChunkMetadata if doc else ChunkMetadata
    for offset in range(0, collection.count(), 512):
        page = collection.get(limit=512, offset=offset, include=["metadatas", "documents"])
        for key, metadata, content in zip(
            page["ids"], page["metadatas"], page["documents"], strict=True
        ):
            yield VectorRecord(key, content, (), codec.from_chroma(metadata))


def _check(config, kinds, compare_sources):
    from chromadb import PersistentClient
    from chromadb.config import Settings

    counts = Counter()
    samples = []
    digests = {}

    def issue(reason, key):
        counts[reason] += 1
        if len(samples) < 20:
            samples.append({"reason": reason, "key": key})

    chroma = config.chromadb.path
    if not (chroma / "chroma.sqlite3").is_file():
        raise IntegrityError("Chroma database is missing")
    with TemporaryDirectory(prefix="rag-check-") as temp:
        clone = Path(temp) / "chroma"
        shutil.copytree(chroma, clone)
        fts = config.search.lexical_backend == "sqlite_fts5"
        db = Path(temp) / "lexical.db"
        if fts:
            _copy_database(config.search.lexical_path, db)
        client = PersistentClient(path=str(clone), settings=Settings(anonymized_telemetry=False))
        try:
            for kind in kinds:
                expected, state_hash = _expected(config, kind, compare_sources, issue)
                machines = {config.equipment.name}
                vectors = {}
                for record in _rows(client, config, kind):
                    key, meta = record.id, record.metadata
                    if key not in expected and not config.generation_root:
                        if meta.equipment != config.equipment.name:
                            continue
                        if kind == "document" and re.fullmatch("upload-[a-f0-9]{64}", meta.document_id):
                            continue
                    if key not in expected:
                        issue("orphan_vector", key)
                    else:
                        path, ordinal, file_hash = expected[key]
                        machines.add(meta.equipment)
                        owner = meta.source_path if kind == "document" else meta.relative_path
                        if (owner != path or meta.chunk_index != ordinal
                                or (file_hash and meta.file_hash != file_hash)):
                            issue("owner_mismatch", key)
                    if kind == "document" and meta.content_hash != hashlib.sha256(
                        record.document.encode("utf-8")
                    ).hexdigest():
                        issue("content_mismatch", key)
                    vectors[key] = _digest(SQLiteFtsStore._record_row(record))
                for key in sorted(expected.keys() - vectors.keys()):
                    issue("missing_vector", key)
                if fts:
                    seen = set()
                    with closing(sqlite3.connect(db)) as conn:
                        for row in conn.execute("SELECT * FROM chunks_fts WHERE source_type=?", (kind,)):
                            key = row[0]
                            if key not in expected and not config.generation_root:
                                if row[2] not in machines or re.fullmatch("upload-[a-f0-9]{64}", row[14]):
                                    continue
                            if key in seen:
                                issue("duplicate_fts", key)
                            seen.add(key)
                            if key not in expected:
                                issue("orphan_fts", key)
                            elif key in vectors and _digest(row) != vectors[key]:
                                issue("fts_mismatch", key)
                    for key in sorted(expected.keys() - seen):
                        issue("missing_fts", key)
                digests[kind] = {
                    "chunks": len(expected), "state_sha256": state_hash,
                    "records_sha256": _digest(vectors),
                }
        finally:
            client.close()
    return {"ok": not counts, "counts": dict(counts), "samples": samples, "stores": digests}


def check_index(config: AppConfig, kinds, *, compare_sources=True):
    try:
        return _check(config, kinds, compare_sources)
    except IntegrityError:
        raise
    except Exception as exc:
        raise IntegrityError(f"Cannot verify index: {exc}") from exc
