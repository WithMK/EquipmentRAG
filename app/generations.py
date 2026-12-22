"""Build isolated folder indexes, then publish both stores via one local pointer."""

from dataclasses import replace
import json
import os
import re
from uuid import uuid4

from app import document_indexer, indexer
from app.baseline import _digest
from app.config import AppConfig, ConfigError
from app.embedding.embedding_service import LocalEmbeddingService
from app.index_guard import marker
from app.integrity import IntegrityError, check_index, kinds_for
from app.retrieval.sqlite_fts import SQLiteFtsStore
from app.vectorstore.chroma_store import PersistentChromaStore
from app.models.document_models import DocumentChunkMetadata


def _root(config):
    root = config.generation_root
    if not root:
        raise ConfigError("Set generation_root to a dedicated local folder")
    sources = [config.source.path, config.embedding.model_path, config.chromadb.path]
    if config.search.reranker_model_path:
        sources.append(config.search.reranker_model_path)
    if config.document:
        sources.extend(config.document.source_paths)
    if any(root.is_relative_to(path) for path in sources):
        raise ConfigError("Keep generation_root outside source, model and Chroma folders")
    return root


def _read(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Missing or invalid generation file: {path}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Invalid generation object: {path}")
    return data


def _write(path, data):
    temporary = path.with_name(uuid4().hex + ".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _directory(config, identity):
    if not isinstance(identity, str) or not re.fullmatch("[a-f0-9]{32}", identity):
        raise ConfigError("Expected a valid generation ID")
    path = _root(config) / identity
    if path.resolve() != path:
        raise ConfigError("Generation directory cannot be redirected")
    return path


def _paths(config, directory):
    return replace(
        config,
        generation_id=None, generation_sources=(),
        chromadb=replace(config.chromadb, path=directory / "chroma"),
        search=replace(config.search, lexical_path=directory / "lexical.db"),
    )


def _binding(config, kinds):
    return {
        kind: (indexer._settings_fingerprint(config) if kind == "code" else
               document_indexer._settings_fingerprint(config, config.document))
        for kind in kinds
    }


def _open(config, identity):
    folder = _directory(config, identity)
    seal = _read(folder / "sealed.json")
    scoped = _paths(config, folder)
    stores = seal.get("stores")
    if not isinstance(stores, dict) or not stores or not set(stores) <= set(kinds_for(scoped, "all")):
        raise ConfigError("Invalid generation scope")
    kinds = tuple(sorted(stores))
    if seal.get("id") != identity or seal.get("binding") != _binding(scoped, kinds):
        raise ConfigError("Generation belongs to another index configuration")
    if not (scoped.chromadb.path / "chroma.sqlite3").is_file() or (
        scoped.search.lexical_backend == "sqlite_fts5" and not scoped.search.lexical_path.is_file()
    ):
        raise ConfigError("Generation storage is missing")
    for kind in kinds:
        path = (indexer._default_state_path(scoped) if kind == "code"
                else document_indexer._default_state_path(scoped, scoped.document))
        if (marker(scoped, kind).exists() or not isinstance(stores[kind], dict)
                or _digest(_read(path)) != stores[kind].get("state_sha256")):
            raise ConfigError(f"Generation {kind} state is incomplete or changed")
    return replace(scoped, generation_id=identity, generation_sources=kinds), stores


def active_config(config: AppConfig) -> AppConfig:
    pointer = _read(_root(config) / "active.json")
    return _open(config, pointer.get("current"))[0]


def _populate(config, kind, embedding, lexical):
    doc = kind == "document"
    if doc:
        vectors = PersistentChromaStore(
            replace(config.chromadb, collection_name=config.document.collection_name),
            embedding.dimension, metadata_type=DocumentChunkMetadata,
        )
        cls = document_indexer.IncrementalDocumentIndexer
    else:
        vectors = PersistentChromaStore(config.chromadb, embedding.dimension)
        cls = indexer.IncrementalSourceIndexer
    try:
        report = cls(config, embedding=embedding, vector_store=vectors, lexical_store=lexical).run()
        if not report.upserted_chunks:
            raise IntegrityError(f"Refusing to publish empty {kind} index")
    finally:
        vectors.close()


def build(config: AppConfig, source_type="all", *, embedding=None):
    """Only a successfully verified directory receives a seal. Never change active.json."""
    identity = uuid4().hex
    folder = _directory(config, identity)
    kinds = kinds_for(config, source_type)
    staged = _paths(config, folder)
    if len(kinds) == 2 and config.document.collection_name == config.chromadb.collection_name:
        raise ConfigError("Code and document collections must differ")
    folder.mkdir(parents=True, exist_ok=False)
    model = embedding or LocalEmbeddingService.shared(staged.embedding)
    lexical = (SQLiteFtsStore(staged.search.lexical_path)
               if staged.search.lexical_backend == "sqlite_fts5" else None)
    try:
        for kind in kinds:
            _populate(staged, kind, model, lexical)
    finally:
        if lexical is not None:
            lexical.close()
    report = check_index(staged, kinds)
    if not report["ok"]:
        raise IntegrityError(f"Stage verification failed: {report['counts']}")
    seal = {"id": identity, "binding": _binding(staged, kinds), "stores": report["stores"]}
    _write(folder / "sealed.json", seal)
    return seal


def verify(config, source_type="all", *, compare_sources=True):
    kinds = kinds_for(config, source_type)
    if config.generation_id and not set(kinds) <= set(config.generation_sources):
        raise ConfigError("Requested source type is outside the published generation")
    report = check_index(config, kinds, compare_sources=compare_sources)
    if config.generation_id:
        directory = _directory(config, config.generation_id)
        stores = _read(directory / "sealed.json")["stores"]
        if any(stores[k] != report["stores"][k] for k in kinds):
            report["counts"]["seal_mismatch"] = 1
            report["ok"] = False
    return report


def switch(config, identity=None, *, rollback=False):
    """Recheck the candidate before one atomic publication. Rollback uses sealed inputs."""
    root = _root(config)
    with (root / "switch.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise IntegrityError("A generation switch is already in progress") from exc
        return _switch_locked(config, identity, rollback)


def _switch_locked(config, identity, rollback):
    pointer = _root(config) / "active.json"
    before = _read(pointer) if pointer.exists() else {}
    if rollback:
        identity = before.get("previous")
        if not identity:
            raise ConfigError("No previous generation")
    selected, _ = _open(config, identity)
    report = verify(selected, compare_sources=not rollback)
    if not report["ok"]:
        raise IntegrityError(f"Generation verification failed: {report['counts']}")
    if before.get("current") == identity:
        return before
    if before != (_read(pointer) if pointer.exists() else {}):
        raise IntegrityError("Active generation changed during verification")
    result = {"current": identity, "previous": before.get("current")}
    _write(pointer, result)
    return result
