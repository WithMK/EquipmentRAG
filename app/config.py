"""Typed configuration loading for EquipmentRAG."""

from __future__ import annotations

import argparse
import json
import re
import os
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath
from typing import Any, Mapping, Sequence

import yaml


DEFAULT_GPU_MIB = 6144
RERANKERS = ("base", "nano", "off")


class ConfigError(ValueError):
    """Raised when the YAML configuration is missing or invalid."""


@dataclass(frozen=True)
class EquipmentConfig:
    name: str


@dataclass(frozen=True)
class SourceConfig:
    path: Path
    include_extensions: tuple[str, ...]
    exclude_directories: tuple[str, ...]
    chunk_size: int
    chunk_overlap: int


@dataclass(frozen=True)
class DocumentConfig:
    enabled: bool
    source_paths: tuple[Path, ...]
    extensions: tuple[str, ...]
    exclude_directories: tuple[str, ...]
    chunk_size: int
    chunk_overlap: int
    collection_name: str


@dataclass(frozen=True)
class VisualDocumentConfig:
    enabled: bool
    tesseract_path: Path | None
    languages: str
    timeout_seconds: int
    pdf_dpi: int
    pdf_ocr: bool
    pptx_image_ocr: bool
    xlsx_chart_extraction: bool


@dataclass(frozen=True)
class EmbeddingConfig:
    model_path: Path
    batch_size: int
    device: str | None
    normalize_embeddings: bool
    precision: str = "auto"
    vram_limit_mib: int | None = None
    cpu_fallback: bool = False


@dataclass(frozen=True)
class ChromaConfig:
    path: Path
    collection_name: str


@dataclass(frozen=True)
class SearchConfig:
    top_k: int
    mode: str = "semantic"
    candidate_multiplier: int = 4
    semantic_weight: float = 0.7
    lexical_weight: float = 0.3
    reranker_model_path: Path | None = None
    reranker_weight: float = 0.5
    reranker_device: str | None = None
    exact_match_enabled: bool = True
    lexical_backend: str = "candidate"
    lexical_path: Path | None = None
    rrf_k: int = 60
    term_aliases: tuple[tuple[str, tuple[str, ...]], ...] = ()
    reranker: str = "off"
    reranker_batch_size: int | None = None
    reranker_precision: str = "auto"
    reranker_cpu_fallback: bool = False
    reranker_max_length: int | None = None

    def __post_init__(self):
        if self.reranker in ("base", "nano") and not re.fullmatch(
                r"cpu|cuda(?::[0-9]+)?", self.reranker_device or ""):
            raise ConfigError("search.reranker_device must be cpu, cuda or cuda:N")


@dataclass(frozen=True)
class LlmConfig:
    provider: str
    base_url: str
    model: str
    request_timeout_seconds: int
    context_tokens: int | None = None
    output_tokens: int = 4096
    safety_tokens: int = 1024


@dataclass(frozen=True)
class LoggingConfig:
    level: str
    path: Path


@dataclass(frozen=True)
class ReadGrant:
    """One server-administered reader identity and approved deployment."""

    token_env: str
    equipment: str
    software_build: str
    generation: str
    project: str | None = None
    repository: str | None = None
    allow_answer: bool = False
    source_commit: str | None = None


def _read_grants(data: Mapping[str, Any]) -> tuple[ReadGrant, ...]:
    if "read_access" not in data:
        return ()
    rows = data["read_access"]
    if not isinstance(rows, list) or not rows:
        raise ConfigError("read_access must contain at least one grant")
    grants = []
    for row in rows:
        if not isinstance(row, Mapping) or set(row) - ReadGrant.__dataclass_fields__.keys():
            raise ConfigError("Invalid read_access fields")
        entry = ReadGrant(
            token_env=_required_string(row, "token_env", "read_access"),
            equipment=_required_string(row, "equipment", "read_access"),
            software_build=_required_string(row, "software_build", "read_access"),
            generation=_required_string(row, "generation", "read_access"),
            project=_optional_string(row, "project", "read_access"),
            repository=_optional_string(row, "repository", "read_access"),
            source_commit=_optional_string(row, "source_commit", "read_access"),
            allow_answer=_boolean(row, "allow_answer", "read_access") if "allow_answer" in row else False,
        )
        if (not re.fullmatch(r"[A-Z_][A-Z_0-9]*", entry.token_env)
                or not re.fullmatch(r"[a-f0-9]{32}", entry.generation)
                or (entry.source_commit and (not entry.repository or not re.fullmatch(r"[0-9a-fA-F]{40}", entry.source_commit)))
                or not (entry.project or entry.repository)):
            raise ConfigError("Invalid token name, scope or generation in read_access")
        grants.append(entry)
    return tuple(grants)


@dataclass(frozen=True)
class AppConfig:
    project_root: Path
    equipment: EquipmentConfig
    source: SourceConfig
    embedding: EmbeddingConfig
    chromadb: ChromaConfig
    search: SearchConfig
    llm: LlmConfig
    logging: LoggingConfig
    document: DocumentConfig | None = None
    visual: VisualDocumentConfig | None = None
    read_access: tuple[ReadGrant, ...] = ()
    generation_root: Path | None = None
    generation_id: str | None = None
    generation_sources: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.generation_id:
            directory = self.generation_root / self.generation_id
            if self.chromadb.path != directory / "chroma" or (
                self.search.lexical_backend == "sqlite_fts5"
                and self.search.lexical_path != directory / "lexical.db"
            ):
                raise ConfigError("Cannot override a published generation's storage paths")

    def safe_summary(self) -> dict[str, Any]:
        """Return a JSON-compatible summary without credential fields."""

        summary = asdict(self)
        summary["search"]["term_alias_count"] = len(summary["search"].pop("term_aliases"))
        return _paths_to_strings(summary)


def _paths_to_strings(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _paths_to_strings(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_paths_to_strings(item) for item in value]
    return value


def _section(data: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = data.get(name)
    if not isinstance(value, Mapping):
        raise ConfigError(f"Missing or invalid '{name}' section")
    return value


def _required_string(data: Mapping[str, Any], key: str, section_name: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"'{section_name}.{key}' must be a non-empty string")
    return value.strip()


def _positive_int(data: Mapping[str, Any], key: str, section_name: str) -> int:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"'{section_name}.{key}' must be a positive integer")
    return value


def _non_negative_int(data: Mapping[str, Any], key: str, section_name: str) -> int:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"'{section_name}.{key}' must be a non-negative integer")
    return value


def _optional_string(
    data: Mapping[str, Any], key: str, section_name: str
) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"'{section_name}.{key}' must be a non-empty string or null")
    return value.strip()


def _boolean(data: Mapping[str, Any], key: str, section_name: str) -> bool:
    value = data.get(key)
    if not isinstance(value, bool):
        raise ConfigError(f"'{section_name}.{key}' must be true or false")
    return value


def _optional_number(
    data: Mapping[str, Any],
    key: str,
    section_name: str,
    default: float,
) -> float:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"'{section_name}.{key}' must be a number")
    converted = float(value)
    if not 0.0 <= converted <= 1.0:
        raise ConfigError(f"'{section_name}.{key}' must be between 0 and 1")
    return converted


def _optional_positive_int(
    data: Mapping[str, Any],
    key: str,
    section_name: str,
    default: int,
) -> int:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"'{section_name}.{key}' must be a positive integer")
    return value


def _string_tuple(data: Mapping[str, Any], key: str, section_name: str) -> tuple[str, ...]:
    value = data.get(key)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ConfigError(f"'{section_name}.{key}' must be a list of strings")
    items = tuple(item.strip() for item in value if isinstance(item, str) and item.strip())
    if len(items) != len(value) or not items:
        raise ConfigError(f"'{section_name}.{key}' must contain non-empty strings")
    return items


def _path_tuple(
    data: Mapping[str, Any],
    key: str,
    section_name: str,
    project_root: Path,
) -> tuple[Path, ...]:
    values = _string_tuple(data, key, section_name)
    return tuple(_resolve_path(value, project_root) for value in values)


def _resolve_path(raw_path: str, project_root: Path) -> Path:
    expanded_text = os.path.expandvars(os.path.expanduser(raw_path))
    expanded = Path(expanded_text)
    if not expanded.is_absolute() and PureWindowsPath(expanded_text).is_absolute():
        return expanded
    if not expanded.is_absolute():
        expanded = project_root / expanded
    return expanded.resolve(strict=False)


def load_config(
    config_path: str | Path = "config/config.yaml", *, resolve_generation: bool = True,
    reranker: str | None = None,
) -> AppConfig:
    """Load and validate a YAML configuration file.

    Relative values in the YAML file are resolved from the project root, which
    is assumed to be the parent directory of the configuration directory.
    """

    path = Path(config_path).expanduser().resolve(strict=False)
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")

    try:
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"Unable to read configuration: {path}") from exc

    return parse_config(parsed, path, resolve_generation=resolve_generation, reranker=reranker)


def parse_config(parsed: Mapping[str, Any], path: Path, *, resolve_generation: bool = True,
                 reranker: str | None = None) -> AppConfig:
    """Validate one already-read YAML snapshot using the same path bindings as load_config."""
    if not isinstance(parsed, Mapping):
        raise ConfigError("Configuration root must be a mapping")

    project_root = path.parent.parent.resolve(strict=False)
    equipment = _section(parsed, "equipment")
    source = _section(parsed, "source")
    embedding = _section(parsed, "embedding")
    chromadb = _section(parsed, "chromadb")
    search = _section(parsed, "search")
    if reranker is not None:
        search = {**search, "reranker": reranker, "reranker_model_path": None}
    search_config = _build_search_config(search, project_root)
    llm = _section(parsed, "llm")
    logging_config = _section(parsed, "logging")
    document_data = parsed.get("document")
    if document_data is not None and not isinstance(document_data, Mapping):
        raise ConfigError("'document' section must be a mapping")
    visual_data = parsed.get("visual")
    if visual_data is not None and not isinstance(visual_data, Mapping):
        raise ConfigError("'visual' section must be a mapping")

    chunk_size = _positive_int(source, "chunk_size", "source")
    chunk_overlap = _non_negative_int(source, "chunk_overlap", "source")
    if chunk_overlap >= chunk_size:
        raise ConfigError("'source.chunk_overlap' must be smaller than 'source.chunk_size'")

    document_config: DocumentConfig | None = None
    if isinstance(document_data, Mapping):
        document_chunk_size = _positive_int(
            document_data, "chunk_size", "document"
        )
        document_chunk_overlap = _non_negative_int(
            document_data, "chunk_overlap", "document"
        )
        if document_chunk_overlap >= document_chunk_size:
            raise ConfigError(
                "'document.chunk_overlap' must be smaller than 'document.chunk_size'"
            )
        extensions = tuple(
            value if value.startswith(".") else f".{value}"
            for value in _string_tuple(document_data, "extensions", "document")
        )
        document_config = DocumentConfig(
            enabled=_boolean(document_data, "enabled", "document"),
            source_paths=_path_tuple(
                document_data,
                "source_paths",
                "document",
                project_root,
            ),
            extensions=tuple(value.casefold() for value in extensions),
            exclude_directories=_string_tuple(
                document_data,
                "exclude_directories",
                "document",
            ),
            chunk_size=document_chunk_size,
            chunk_overlap=document_chunk_overlap,
            collection_name=_required_string(
                document_data,
                "collection_name",
                "document",
            ),
        )

    provider = _required_string(llm, "provider", "llm").lower()
    if provider not in {"llama_cpp", "ollama"}:
        raise ConfigError("'llm.provider' must be 'llama_cpp' or 'ollama'")

    level = _required_string(logging_config, "level", "logging").upper()
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ConfigError("'logging.level' is invalid")

    device = _optional_string(embedding, "device", "embedding")
    precision = embedding.get("precision", "auto")
    if precision not in ("auto", "float16"):
        raise ConfigError("embedding.precision must be auto or float16")
    limit = _positive_int(embedding, "vram_limit_mib", "embedding") if "vram_limit_mib" in embedding else None
    fallback = _boolean(embedding, "cpu_fallback", "embedding") if "cpu_fallback" in embedding else False
    gpu_reranker = (search_config.reranker in ("base", "nano")
                    and search_config.reranker_device.startswith("cuda"))
    if gpu_reranker:
        # Upgrading an auto-device YAML must not leave BGE outside the managed GPU budget.
        if device is None:
            device = search_config.reranker_device
        if device.startswith("cuda") and limit is None:
            limit = DEFAULT_GPU_MIB
            fallback = embedding.get("cpu_fallback", True)
    # A CPU embedding can still supply the shared allocator limit for a CUDA KURE model.
    embedding_limit = limit and not (device == "cpu" and gpu_reranker)
    if (embedding_limit or fallback or precision != "auto") and not re.fullmatch(r"cuda(?::[0-9]+)?", device or ""):
        raise ConfigError("GPU options require embedding.device cuda or cuda:N")

    context = _positive_int(llm, "context_tokens", "llm") if "context_tokens" in llm else None
    output = _optional_positive_int(llm, "output_tokens", "llm", 4096)
    safety = _non_negative_int(llm, "safety_tokens", "llm") if "safety_tokens" in llm else 1024
    if context is not None:
        if provider != "llama_cpp" or context <= output + safety:
            raise ConfigError("llm.context_tokens requires llama_cpp and space for input after output and safety")
    elif "output_tokens" in llm or "safety_tokens" in llm:
        raise ConfigError("Set llm.context_tokens to enable token management")

    root = _optional_string(parsed, "generation_root", "config")
    config = AppConfig(
        read_access=_read_grants(parsed),
        generation_root=_resolve_path(root, project_root) if root else None,
        project_root=project_root,
        equipment=EquipmentConfig(name=_required_string(equipment, "name", "equipment")),
        source=SourceConfig(
            path=_resolve_path(_required_string(source, "path", "source"), project_root),
            include_extensions=_string_tuple(source, "include_extensions", "source"),
            exclude_directories=_string_tuple(source, "exclude_directories", "source"),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        ),
        embedding=EmbeddingConfig(
            model_path=_resolve_path(
                _required_string(embedding, "model_path", "embedding"), project_root
            ),
            batch_size=_positive_int(embedding, "batch_size", "embedding"),
            device=device, precision=precision, vram_limit_mib=limit, cpu_fallback=fallback,
            normalize_embeddings=_boolean(
                embedding, "normalize_embeddings", "embedding"
            ),
        ),
        chromadb=ChromaConfig(
            path=_resolve_path(_required_string(chromadb, "path", "chromadb"), project_root),
            collection_name=_required_string(chromadb, "collection_name", "chromadb"),
        ),
        search=search_config,
        llm=LlmConfig(
            provider=provider,
            context_tokens=context, output_tokens=output, safety_tokens=safety,
            base_url=_required_string(llm, "base_url", "llm").rstrip("/"),
            model=_required_string(llm, "model", "llm"),
            request_timeout_seconds=_positive_int(
                llm, "request_timeout_seconds", "llm"
            ),
        ),
        logging=LoggingConfig(
            level=level,
            path=_resolve_path(
                _required_string(logging_config, "path", "logging"), project_root
            ),
        ),
        document=document_config,
        visual=_build_visual_config(visual_data, project_root),
    )
    if config.read_access and not config.generation_root:
        raise ConfigError("read_access requires a published generation_root")
    if config.generation_root and resolve_generation:
        from app.generations import active_config

        return active_config(config)
    return config


def _term_aliases(search: Mapping[str, Any]) -> tuple[tuple[str, tuple[str, ...]], ...]:
    table = search.get("term_aliases", {})
    if not isinstance(table, Mapping) or len(table) > 256:
        raise ConfigError("search.term_aliases must be a mapping of up to 256 terms")

    def valid(word):
        return isinstance(word, str) and re.fullmatch(r"[a-zA-Z_가-힣]{2,48}", word)

    result = {}
    for key, values in table.items():
        if (not valid(key) or key.casefold() in result or not isinstance(values, list)
                or not 1 <= len(values) <= 8 or not all(valid(word) for word in values)):
            raise ConfigError("Invalid or duplicate search.term_aliases entry")
        result[key.casefold()] = tuple(dict.fromkeys(values))
    return tuple(result.items())


def _reranker_options(search: Mapping[str, Any], project_root: Path) -> dict[str, Any]:
    """Resolve a named local export or the original, explicit CrossEncoder path."""
    reranker_path_value = _optional_string(search, "reranker_model_path", "search")
    # Keep old YAML files with a custom path or no reranker working as before.
    profile = search.get("reranker", "off")
    if profile is False:  # PyYAML also parses unquoted "off" as False.
        profile = "off"
    if not isinstance(profile, str) or profile.strip().lower() not in RERANKERS:
        raise ConfigError("search.reranker must be base, nano or off")
    profile = profile.strip().lower()
    if reranker_path_value and "reranker" in search:
        raise ConfigError("Choose search.reranker or search.reranker_model_path, not both")
    if reranker_path_value:
        profile = "custom"
    kure = profile in ("base", "nano")
    if kure:
        directory = _optional_string(search, "reranker_models_dir", "search") or "./models"
        reranker_path_value = str(Path(directory) / f"KURE-Reranker-{profile}")
    reranker_device = _optional_string(search, "reranker_device", "search")
    if kure:
        reranker_device = reranker_device or "cuda:0"
    precision = search.get("reranker_precision", "bfloat16" if kure else "auto")
    if precision not in ("auto", "float16", "bfloat16", "float32"):
        raise ConfigError("Invalid search.reranker_precision")
    batch = {"base": 2, "nano": 8}.get(profile)
    if "reranker_batch_size" in search:
        batch = _positive_int(search, "reranker_batch_size", "search")
    length = 8192 if kure else None
    if "reranker_max_length" in search:
        length = _positive_int(search, "reranker_max_length", "search")
        if kure and length > 8192:
            raise ConfigError("KURE search.reranker_max_length cannot exceed 8192")
    cpu_fallback = (_boolean(search, "reranker_cpu_fallback", "search")
                    if "reranker_cpu_fallback" in search else kure)
    return dict(
        reranker=profile, reranker_device=reranker_device, reranker_batch_size=batch,
        reranker_precision=precision, reranker_cpu_fallback=cpu_fallback, reranker_max_length=length,
        reranker_model_path=_resolve_path(reranker_path_value, project_root) if reranker_path_value else None,
        reranker_weight=_optional_number(search, "reranker_weight", "search", 0.5),
    )


def _build_search_config(
    search: Mapping[str, Any],
    project_root: Path,
) -> SearchConfig:
    mode_value = search.get("mode", "semantic")
    if not isinstance(mode_value, str) or mode_value.strip().lower() not in {
        "semantic",
        "hybrid",
    }:
        raise ConfigError("'search.mode' must be 'semantic' or 'hybrid'")
    semantic_weight = _optional_number(
        search,
        "semantic_weight",
        "search",
        0.7,
    )
    lexical_weight = _optional_number(
        search,
        "lexical_weight",
        "search",
        0.3,
    )
    if semantic_weight + lexical_weight <= 0:
        raise ConfigError(
            "'search.semantic_weight' and 'search.lexical_weight' cannot both be zero"
        )
    exact_match_enabled = search.get("exact_match_enabled", True)
    if not isinstance(exact_match_enabled, bool):
        raise ConfigError("'search.exact_match_enabled' must be a boolean")
    lexical_backend = search.get("lexical_backend", "candidate")
    if not isinstance(lexical_backend, str) or lexical_backend.strip().lower() not in {
        "candidate",
        "sqlite_fts5",
    }:
        raise ConfigError(
            "'search.lexical_backend' must be 'candidate' or 'sqlite_fts5'"
        )
    lexical_path_value = search.get("lexical_path")
    if lexical_path_value is not None and (
        not isinstance(lexical_path_value, str) or not lexical_path_value.strip()
    ):
        raise ConfigError("'search.lexical_path' must be a non-empty string or null")
    if lexical_backend.strip().lower() == "sqlite_fts5" and lexical_path_value is None:
        raise ConfigError(
            "'search.lexical_path' is required for the sqlite_fts5 backend"
        )
    return SearchConfig(
        top_k=_positive_int(search, "top_k", "search"),
        mode=mode_value.strip().lower(),
        candidate_multiplier=_optional_positive_int(
            search,
            "candidate_multiplier",
            "search",
            4,
        ),
        semantic_weight=semantic_weight,
        lexical_weight=lexical_weight,
        **_reranker_options(search, project_root),
        exact_match_enabled=exact_match_enabled,
        lexical_backend=lexical_backend.strip().lower(),
        lexical_path=(
            _resolve_path(lexical_path_value, project_root)
            if isinstance(lexical_path_value, str)
            else None
        ),
        rrf_k=_optional_positive_int(search, "rrf_k", "search", 60),
        term_aliases=_term_aliases(search),
    )


def _build_visual_config(
    visual: Mapping[str, Any] | None,
    project_root: Path,
) -> VisualDocumentConfig | None:
    if visual is None:
        return None
    enabled = _boolean(visual, "enabled", "visual")
    tesseract_value = visual.get("tesseract_path")
    if tesseract_value is not None and (
        not isinstance(tesseract_value, str) or not tesseract_value.strip()
    ):
        raise ConfigError("'visual.tesseract_path' must be a string or null")
    languages = _required_string(visual, "languages", "visual")
    pdf_ocr = _boolean(visual, "pdf_ocr", "visual")
    pptx_image_ocr = _boolean(visual, "pptx_image_ocr", "visual")
    if enabled and (pdf_ocr or pptx_image_ocr) and tesseract_value is None:
        raise ConfigError(
            "'visual.tesseract_path' is required when OCR is enabled"
        )
    return VisualDocumentConfig(
        enabled=enabled,
        tesseract_path=(
            _resolve_path(tesseract_value, project_root)
            if isinstance(tesseract_value, str)
            else None
        ),
        languages=languages,
        timeout_seconds=_positive_int(visual, "timeout_seconds", "visual"),
        pdf_dpi=_positive_int(visual, "pdf_dpi", "visual"),
        pdf_ocr=pdf_ocr,
        pptx_image_ocr=pptx_image_ocr,
        xlsx_chart_extraction=_boolean(
            visual,
            "xlsx_chart_extraction",
            "visual",
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate EquipmentRAG configuration")
    parser.add_argument("--config", default="config/config.yaml", help="YAML configuration path")
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        parser.error(str(exc))

    print(json.dumps(config.safe_summary(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
