"""Offline-only Sentence Transformers embedding service."""

from __future__ import annotations

import argparse
import gc
import json
import os
import tempfile
import threading
import weakref
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Sequence

from app.config import EmbeddingConfig, load_config


class EmbeddingError(RuntimeError):
    """Raised when a local embedding model cannot be loaded or used."""


@dataclass(frozen=True)
class EmbeddingModelInfo:
    model_path: str
    dimension: int
    device: str | None
    normalize_embeddings: bool


_registry_lock = threading.Lock()
_services = weakref.WeakValueDictionary()
_cuda_limits: dict[int, float] = {}


def _gpu_lease(index: int):
    """Exclusive per-device lock for managed EquipmentRAG processes sharing a temp directory."""
    path = Path(tempfile.gettempdir()) / f"equipmentrag-cuda-{index}.lock"
    stream = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError):
        stream.close()
        return None
    except OSError:
        stream.close()
        raise
    return stream


class LocalEmbeddingService:
    """Load one local Sentence Transformers model and reuse it for encoding.

    The service rejects non-existent model directories before importing the ML
    runtime and always passes ``local_files_only=True`` to prevent Hub access.
    Model creation is lazy and protected by a lock so repeated or concurrent
    calls reuse a single in-memory model instance.
    """

    @classmethod
    def shared(cls, config: EmbeddingConfig) -> LocalEmbeddingService:
        """One lazy service per execution profile in this process, without pinning retired models."""
        key = replace(config, model_path=config.model_path.resolve())
        with _registry_lock:
            service = _services.get(key)
            if service is None:
                service = cls(key)
                _services[key] = service
            return service

    def __init__(self, config: EmbeddingConfig) -> None:
        self._config = config
        self._model: Any | None = None
        self._dimension: int | None = None
        self._lock = threading.RLock()
        self._device = config.device
        self._batch_size = config.batch_size
        self._torch = None
        self._gpu = None
        self._fallback = None
        self._oom_count = 0
        self._release = None
        self._effective_limit = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def dimension(self) -> int:
        self.load()
        if self._dimension is None:  # pragma: no cover - defensive invariant
            raise EmbeddingError("Embedding dimension is unavailable")
        return self._dimension

    @property
    def info(self) -> EmbeddingModelInfo:
        return EmbeddingModelInfo(
            model_path=str(self._config.model_path),
            dimension=self.dimension,
            device=self._device,
            normalize_embeddings=self._config.normalize_embeddings,
        )

    def _prepare_cuda(self):
        import torch

        cuda = torch.cuda
        if not cuda.is_available():
            self._use_cpu("cuda_unavailable")
            return
        self._torch = torch
        index = int(self._device.split(":")[1]) if ":" in self._device else cuda.current_device()
        self._gpu = index
        if self._config.vram_limit_mib:
            lease = _gpu_lease(index)
            if lease is None:
                self._gpu = None
                self._use_cpu("cuda_busy")
                return
            self._release = weakref.finalize(self, lease.close)
            total = cuda.get_device_properties(index).total_memory
            requested = self._config.vram_limit_mib * 2**20 / total
            # PyTorch's allocator is process-wide. Never relax a tighter limit.
            with _registry_lock:
                getter = getattr(cuda.memory, "get_per_process_memory_fraction", None)
                limit = min(requested, _cuda_limits.get(index, 1.0), getter(index) if getter else 1.0)
                cuda.set_per_process_memory_fraction(limit, index)
                _cuda_limits[index] = limit
                self._effective_limit = round(limit * total / 2**20)

    def _release_gpu(self):
        if self._release:
            self._release()
        self._gpu = None
        self._effective_limit = None

    def resource_status(self) -> dict:
        """Report allocator and device-wide measurements without loading a model."""
        with self._lock:
            data = dict(loaded=self.is_loaded, requested_device=self._config.device,
                        device=self._device, precision=self._config.precision if self._gpu is not None else "auto",
                        batch_size=self._batch_size, vram_limit_mib=self._config.vram_limit_mib,
                        effective_limit_mib=self._effective_limit, oom_count=self._oom_count, fallback=self._fallback)
            if self._gpu is not None:
                cuda, i = self._torch.cuda, self._gpu
                free, total = cuda.mem_get_info(i)
                data.update(free_mib=free // 2**20, total_mib=total // 2**20,
                            allocated_mib=cuda.memory_allocated(i) // 2**20,
                            reserved_mib=cuda.memory_reserved(i) // 2**20,
                            peak_reserved_mib=cuda.max_memory_reserved(i) // 2**20)
            return data

    def _cuda_oom(self, exc):
        if self._gpu is None:
            return False
        return isinstance(exc, self._torch.cuda.OutOfMemoryError) or "cuda out of memory" in str(exc).lower()

    def _use_cpu(self, reason):
        if not self._config.cpu_fallback:
            if self._model is None:
                self._release_gpu()
            raise EmbeddingError(f"Embedding failed ({reason}); CPU fallback disabled")
        self._model = None
        if self._gpu is not None:
            gc.collect()
            self._torch.cuda.empty_cache()
        self._release_gpu()
        self._device = "cpu"
        self._fallback = reason

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            path = self._config.model_path.resolve()
            if not path.is_dir():
                raise EmbeddingError(f"Local embedding model directory not found: {path}")

            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise EmbeddingError("sentence-transformers is not installed; install requirements.txt") from exc

            while True:
                try:
                    if (self._device or "").startswith("cuda") and self._gpu is None:
                        self._prepare_cuda()
                    options: dict[str, Any] = {"local_files_only": True}
                    if self._device is not None:
                        options["device"] = self._device
                    if self._gpu is not None and self._config.precision == "float16":
                        options["model_kwargs"] = {"torch_dtype": self._torch.float16}
                    model = SentenceTransformer(str(path), **options)
                    dimension = self._read_dimension(model)
                    if self._dimension is not None and self._dimension != dimension:
                        raise EmbeddingError("Embedding dimension changed during fallback")
                    self._dimension = dimension
                    self._model = model
                    return
                except EmbeddingError:
                    self._release_gpu()
                    raise
                except Exception as exc:
                    if not self._cuda_oom(exc):
                        self._release_gpu()
                        raise EmbeddingError(f"Unable to load local embedding model: {path}") from exc
                # Release the exception traceback before allocating the CPU model.
                self._oom_count += 1
                model = None
                self._use_cpu("cuda_load_oom")

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed generic text with the model's standard encoding method."""

        return self._embed(texts, preferred_method="encode")

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed source chunks using document-aware encoding when available."""

        return self._embed(texts, preferred_method="encode_document")

    def embed_query(self, text: str) -> list[float]:
        """Embed one search query using query-aware encoding when available."""

        rows = self._embed([text], preferred_method="encode_query")
        return rows[0]

    def _embed(self, texts: Sequence[str], preferred_method: str) -> list[list[float]]:
        validated = self._validate_texts(texts)
        # Serialize inference with retries so indexing and search cannot both
        # allocate activation buffers or change the active model at once.
        with self._lock:
            while True:
                self.load()
                try:
                    return self._encode(validated, preferred_method)
                except Exception as exc:
                    if not self._cuda_oom(exc):
                        raise EmbeddingError("Embedding generation failed") from exc
                self._oom_count += 1
                actual = min(self._batch_size, len(validated))
                if actual > 1:
                    self._batch_size = actual // 2
                    self._torch.cuda.empty_cache()
                else:
                    self._use_cpu("cuda_encode_oom")

    def _encode(self, validated, preferred_method):
        encoder: Callable[..., Any] | None = getattr(self._model, preferred_method, None)
        if not callable(encoder):
            encoder = getattr(self._model, "encode", None)
        if not callable(encoder):
            raise EmbeddingError("Embedding model does not provide an encode method")
        result = encoder(
            validated,
            batch_size=self._batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=self._config.normalize_embeddings,
        )
        return self._to_float_rows(result, expected_rows=len(validated))

    @staticmethod
    def _validate_texts(texts: Sequence[str]) -> list[str]:
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise EmbeddingError("texts must be a sequence of non-empty strings")
        validated = list(texts)
        if not validated or any(
            not isinstance(text, str) or not text.strip() for text in validated
        ):
            raise EmbeddingError("texts must contain non-empty strings")
        return validated

    @staticmethod
    def _read_dimension(model: Any) -> int:
        getter = getattr(model, "get_embedding_dimension", None)
        if not callable(getter):
            getter = getattr(model, "get_sentence_embedding_dimension", None)
        if not callable(getter):
            raise EmbeddingError("Embedding model does not expose its output dimension")

        dimension = getter()
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
            raise EmbeddingError("Embedding model returned an invalid output dimension")
        return dimension

    def _to_float_rows(self, value: Any, expected_rows: int) -> list[list[float]]:
        converted = value.tolist() if hasattr(value, "tolist") else value
        if not isinstance(converted, list) or len(converted) != expected_rows:
            raise EmbeddingError("Embedding model returned an unexpected batch shape")

        rows: list[list[float]] = []
        for row in converted:
            if not isinstance(row, (list, tuple)) or len(row) != self.dimension:
                raise EmbeddingError("Embedding model returned an unexpected vector shape")
            try:
                rows.append([float(item) for item in row])
            except (TypeError, ValueError) as exc:
                raise EmbeddingError("Embedding vector contains a non-numeric value") from exc
        return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a local embedding model")
    parser.add_argument("--config", default="config/config.yaml", help="YAML configuration path")
    parser.add_argument("--text", default="로컬 임베딩 모델 확인", help="Sample text")
    parser.add_argument(
        "--task",
        choices=("query", "document"),
        default="query",
        help="Encoding task used for the sample",
    )
    args = parser.parse_args()

    service = LocalEmbeddingService(load_config(args.config).embedding)
    try:
        if args.task == "query":
            vector = service.embed_query(args.text)
        else:
            vector = service.embed_documents([args.text])[0]
    except EmbeddingError as exc:
        parser.error(str(exc))

    print(
        json.dumps(
            {
                "model": asdict(service.info),
                "resources": service.resource_status(),
                "task": args.task,
                "vector_length": len(vector),
                "vector_preview": vector[:8],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
