"""Fail closed across interrupted folder writes. Do not clear other writers' markers."""

from contextlib import closing, contextmanager
import json
import os
import sqlite3

from app.retrieval.sqlite_fts import SQLiteFtsStore


def marker(config, kind):
    return config.chromadb.path / f".{kind}-index.pending"


def check_read(config, kind, error):
    if config.generation_id and kind not in config.generation_sources:
        raise error(f"No {kind} collection in this generation")
    if config.generation_id and (
        not (config.chromadb.path / "chroma.sqlite3").is_file()
        or (config.search.lexical_backend == "sqlite_fts5"
            and not config.search.lexical_path.is_file())
    ):
        raise error("Published generation storage is missing")
    if marker(config, kind).exists():
        raise error(f"Incomplete {kind} index. Check the index and rebuild in a new generation.")


def check_write(config, kind, error):
    paths = [config.chromadb.path]
    if config.search.lexical_backend == "sqlite_fts5":
        paths.append(config.search.lexical_path)
    if config.generation_id or any((path.parent / "sealed.json").exists() for path in paths):
        raise error("Published indexes are read-only. Build a new generation.")
    if marker(config, kind).exists():
        raise error(f"Cannot begin {kind} index write. Check {marker(config, kind)}")


@contextmanager
def publishing(config, kind, error, state_path, previous, exists):
    check_write(config, kind, error)
    path = marker(config, kind)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="ascii") as stream:
            stream.write(str(os.getpid()))
            stream.flush()
            os.fsync(stream.fileno())
    except OSError as exc:
        raise error(f"Cannot begin {kind} index write. Check {path}") from exc
    # A writer may have completed while this process was scanning/embedding.
    # Revalidate under the marker before deleting anything.
    try:
        if state_path.exists() != exists or (
            exists and json.loads(state_path.read_text(encoding="utf-8")) != previous.to_dict()
        ):
            raise ValueError("Manifest changed")
    except (OSError, ValueError) as exc:
        path.unlink()
        raise error("Index state changed during preparation. Re-run the scan.") from exc
    # Deliberately retain the marker on any exception or process termination.
    yield
    path.unlink()


def verify_skipped(config, kind, previous, skipped, store, error):
    """A manifest alone must not hide an erased FTS table on incremental runs."""
    if not skipped or config.search.lexical_backend != "sqlite_fts5":
        return
    if store is not None and not isinstance(store, SQLiteFtsStore):
        return
    needed = {key for path in skipped for key in previous.files[path].chunk_ids}
    if not needed:
        return
    path = config.search.lexical_path
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            for (key,) in db.execute(
                "SELECT chunk_id FROM chunks_fts WHERE source_type=?", (kind,)
            ):
                needed.discard(key)
    except sqlite3.Error as exc:
        raise error(f"Unable to verify skipped {kind} FTS records") from exc
    if needed:
        raise error(f"Missing {len(needed)} {kind} FTS records. Check and rebuild the index.")
