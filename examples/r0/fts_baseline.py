"""Reproduce the synthetic FTS-only audit with disposable SQLite and state."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from app.config import load_config
from app.document_indexer import IncrementalDocumentIndexer
from app.evaluation import evaluate_retrieval
from app.indexer import IncrementalSourceIndexer
from app.rag_service import _source_from_lexical
from app.retrieval.sqlite_fts import SQLiteFtsStore, metadata_filters


class _UnusedEmbedding:
    """The indexers require one vector per chunk. No vectors are stored or scored."""

    def embed_documents(self, texts):
        return [[1.0] for _ in texts]


class _DiscardVectors:
    def delete_by_equipment(self, equipment):
        return 0

    def delete_by_file_path(self, *args, **kwargs):
        return 0

    def upsert(self, records):
        return len(records)


class _FtsOnly:
    def __init__(self, store, source_type):
        self.store = store
        self.source_type = source_type

    def retrieve(self, query, *, top_k, filters):
        mixed = self.source_type == "all"
        results = []
        for kind in ("code", "document") if mixed else (self.source_type,):
            scope = getattr(filters, kind) if mixed else filters
            results.extend(self.store.search(
                query, top_k, filters=metadata_filters(scope, source_type=kind)
            ))
        # Scores are reciprocal ranks within each type. Stable ties favor code.
        results.sort(key=lambda result: -result.score)
        return tuple(_source_from_lexical(row) for row in results[:top_k])


def run(*, equipment_terms=False):
    root = Path(__file__).resolve().parent
    config = load_config(root / "config/hybrid.yaml")
    with TemporaryDirectory(prefix="equipment-r0-") as temp:
        db = Path(temp) / "fts.db"
        config = replace(
            config,
            chromadb=replace(config.chromadb, path=Path(temp) / "chroma"),
            search=replace(config.search, lexical_path=db),
        )
        store = SQLiteFtsStore(db, equipment_terms=equipment_terms)
        try:
            for indexer in (IncrementalSourceIndexer, IncrementalDocumentIndexer):
                indexer(
                    config, embedding=_UnusedEmbedding(), vector_store=_DiscardVectors(),
                    lexical_store=store,
                ).run()
            return {
                k: evaluate_retrieval(
                    config, root / "cases.jsonl", default_top_k=k,
                    service_factory=lambda _, kind: _FtsOnly(store, kind),
                ).summary()
                for k in (1, 3, 5)
            }
        finally:
            store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--equipment-terms", action="store_true", help="Use R3 lexical rules")
    args = parser.parse_args()
    print(json.dumps({"channel": "fts_only", "equipment_terms": args.equipment_terms,
                      "results": run(equipment_terms=args.equipment_terms)}, indent=2))
