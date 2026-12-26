"""R0 input inventory. Never initialize an index, embedding provider or LLM."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path

from app import __version__
from app.api import ApiRequestError, build_json_filters
from app.config import AppConfig
from app.ownership import conflicts
from app.evaluation import (
    EvaluationError, dataset_digest, load_evaluation_dataset, search_settings,
)
from app.parsers.csharp_parser import CSharpSourceError, CSharpSourceScanner
from app.parsers.document_parser import DocumentParseError, build_normalized_document
from app.parsers.document_scanner import DocumentScanError, DocumentScanner


class BaselineError(RuntimeError):
    """Incomplete inventory or unsafe output location."""


def _digest(value: object) -> str:
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _model(path: Path, hash_models: bool) -> dict:
    result = {"name": path.name, "directory_exists": path.is_dir()}
    if hash_models and path.is_dir():
        def fail(error: OSError) -> None:
            raise error

        manifest = {}
        for directory, _, names in os.walk(path, onerror=fail):
            for name in names:
                item = Path(directory) / name
                with item.open("rb") as stream:
                    manifest[item.relative_to(path).as_posix()] = hashlib.file_digest(
                        stream, "sha256"
                    ).hexdigest()
        result.update(file_count=len(manifest), manifest_sha256=_digest(manifest))
    return result


def _inventory(config: AppConfig, source_type: str) -> tuple[list, list]:
    files = []
    collisions = []
    paths = defaultdict(list)
    if source_type in ("code", "all"):
        for source in CSharpSourceScanner(config.source, strict=True).scan():
            files.append({
                "kind": "code", "path": source.relative_path,
                "sha256": source.file_hash, "encoding": source.encoding,
            })

    document = config.document
    if source_type == "document" and not (document and document.enabled):
        raise BaselineError("Document indexing is disabled")
    if source_type != "code" and document and document.enabled:
        sources = DocumentScanner(document, strict=True).scan()
        collisions = conflicts(sources, config.equipment.name, versioned=bool(config.generation_root))
        for source in sources:
            # Same defaults, scalar normalization and physical key as the indexer.
            doc = build_normalized_document(source, [])
            equipment = doc.equipment or config.equipment.name
            paths[source.relative_path].append(source.relative_path)
            files.append({
                "kind": "document", "path": source.relative_path,
                "sha256": source.file_hash, "state_sha256": source.state_hash,
                "equipment": equipment, "project": doc.project or source.root_name,
                "document_id": doc.document_id, "revision": doc.revision,
                "status": doc.document_status, "is_latest": doc.is_latest,
                "implicit_latest": source.metadata.get("is_latest") is None,
            })
    collisions.extend(
        {"reason": "duplicate_path", "paths": sorted(group)}
        for group in paths.values() if len(group) > 1
    )
    return sorted(files, key=lambda row: (row["kind"], row["path"])), collisions


def build_baseline(
    config: AppConfig, *, source_type: str = "all",
    dataset: Path | None = None, hash_models: bool = False,
) -> dict:
    """Scan enabled filesystem sources and validate optional questions without retrieval."""
    if source_type not in {"code", "document", "all"}:
        raise BaselineError("Invalid source type")
    try:
        files, collisions = _inventory(config, source_type)
        embedding = _model(config.embedding.model_path, hash_models)
        reranker = config.search.reranker_model_path
        ranker = _model(reranker, hash_models) if reranker else None
        questions = None
        if dataset:
            cases = load_evaluation_dataset(dataset)
            for case in cases:
                build_json_filters(case.filters, case.source_type, config)
            questions = {"case_count": len(cases), "sha256": dataset_digest(cases)}
    except (CSharpSourceError, DocumentScanError, DocumentParseError, OSError,
            ValueError, TypeError, ApiRequestError, EvaluationError) as exc:
        raise BaselineError(f"Incomplete baseline: {exc}") from exc

    counts = {kind: sum(row["kind"] == kind for row in files)
              for kind in ("code", "document")}
    # Include resolved paths in the fingerprint only. Never serialize the LLM endpoint.
    settings = {name: getattr(config, name) for name in (
        "source", "equipment", "document", "visual", "embedding", "chromadb", "search"
    )}
    return {
        "schema_version": 1, "app_version": __version__, "source_type": source_type,
        "settings_sha256": _digest({k: asdict(v) if v else None for k, v in settings.items()}),
        "search": search_settings(config),
        "document_enabled": bool(config.document and config.document.enabled),
        "embedding": embedding, "reranker": ranker,
        "dataset": questions, "counts": counts, "files": files,
        "inventory_sha256": _digest(files), "collisions": collisions,
    }


def save_baseline(config: AppConfig, output: Path, report: dict) -> None:
    """Only create a new JSON file outside source, model and index locations."""
    output = output.expanduser().resolve()
    protected = [config.source.path, config.chromadb.path, config.embedding.model_path]
    if config.generation_root:
        protected.append(config.generation_root)
    if config.document:
        protected.extend(config.document.source_paths)
    if config.search.reranker_model_path:
        protected.append(config.search.reranker_model_path)
    if config.search.lexical_path:
        protected.append(config.search.lexical_path)
    if output.suffix.lower() != ".json" or any(
        output.is_relative_to(path.resolve()) for path in protected
    ):
        raise BaselineError("Choose a new .json file outside sources, models and indexes")
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except OSError as exc:
        raise BaselineError(f"Cannot create baseline: {exc}") from exc
