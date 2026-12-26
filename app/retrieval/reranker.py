"""Offline Sentence Transformers Cross-Encoder reranking."""

from __future__ import annotations

import math
from pathlib import Path
import threading
from typing import Any, Sequence
import weakref

from app.config import AppConfig, DEFAULT_GPU_MIB
from app.model_runtime import LocalModelRuntime


class RerankerError(RuntimeError):
    """Raised when a local reranker cannot be loaded or evaluated."""


_registry_lock = threading.Lock()
_services = weakref.WeakValueDictionary()


class LocalCrossEncoderReranker(LocalModelRuntime):
    """Reuse one lazy local model across search sources, API sessions and evaluation."""

    @classmethod
    def shared(cls, config: AppConfig) -> LocalCrossEncoderReranker | None:
        search = config.search
        if search.reranker_model_path is None or not search.reranker_weight:
            return None
        path = search.reranker_model_path.resolve()
        profile = search.reranker if search.reranker in ("base", "nano") else "custom"
        limit = config.embedding.vram_limit_mib
        if profile != "custom":
            limit = limit or DEFAULT_GPU_MIB
        device = search.reranker_device
        if device is None and limit:
            device = config.embedding.device
        options = dict(profile=profile, device=device,
                       batch_size=search.reranker_batch_size or config.embedding.batch_size,
                       precision=search.reranker_precision, max_length=search.reranker_max_length,
                       cpu_fallback=search.reranker_cpu_fallback, vram_limit_mib=limit)
        key = (path, *options.values())
        with _registry_lock:
            service = _services.get(key)
            if service is None:
                service = cls(path, **options)
                _services[key] = service
            return service

    def __init__(
        self,
        model_path: Path,
        *,
        device: str | None = None,
        batch_size: int = 16,
        precision: str = "auto",
        max_length: int | None = None,
        profile: str = "custom",
        cpu_fallback: bool = False,
        vram_limit_mib: int | None = None,
    ) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise RerankerError("reranker batch_size must be a positive integer")
        super().__init__(role="reranker", error=RerankerError, device=device,
                         precision=precision, batch_size=batch_size, vram_limit_mib=vram_limit_mib,
                         cpu_fallback=cpu_fallback)
        self._model_path = model_path
        self._profile = profile
        self._max_length = max_length

    def resource_status(self) -> dict:
        with self._lock:
            data = super().resource_status()
            dtype = getattr(self._model, "dtype", None)
            if dtype is not None:
                data["precision"] = str(dtype).removeprefix("torch.")
            return dict(data, profile=self._profile, max_length=self._max_length,
                        requested_precision=self._precision, cpu_fallback=self._cpu_fallback)

    def _load_model(self, path: Path):
        # A partial Base export without LogitScore could load as a different classifier.
        if self._profile == "base":
            for name in ("modules.json", "1_LogitScore/config.json", "chat_template.jinja"):
                if not (path / name).is_file():
                    raise RerankerError(f"Incomplete KURE-Reranker-base export, missing {name}")
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RerankerError("Install requirements.txt for local reranking") from exc
        options: dict[str, Any] = {"local_files_only": True, "trust_remote_code": False}
        if self._device is not None:
            options["device"] = self._device
        if self._max_length is not None:
            options["max_length"] = self._max_length
        if self._gpu is not None and self._precision != "auto":
            options["model_kwargs"] = {"dtype": getattr(self._torch, self._precision)}
        elif self._profile in ("base", "nano"):
            # Use the checkpoint dtype on CPU, independently of CUDA precision.
            options["model_kwargs"] = {"dtype": "auto"}
        return CrossEncoder(str(path), **options)

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not isinstance(query, str) or not query.strip():
            raise RerankerError("reranker query must be a non-empty string")
        if isinstance(documents, (str, bytes)) or not isinstance(documents, Sequence):
            raise RerankerError("reranker documents must be a sequence")
        values = list(documents)
        if not values:
            return []
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise RerankerError("reranker documents must contain non-empty strings")
        pairs = [(query.strip(), document) for document in values]
        return self._infer(len(pairs), self._predict, "Local reranker prediction failed",
                           "cuda_predict_oom", pairs)

    def _predict(self, pairs):
        scores = self._model.predict(pairs, batch_size=self._batch_size,
                                     show_progress_bar=False, convert_to_numpy=True)
        converted = scores.tolist() if hasattr(scores, "tolist") else scores
        if not isinstance(converted, list) or len(converted) != len(pairs):
            raise RerankerError("Local reranker returned an unexpected score count")
        normalized: list[float] = []
        for value in converted:
            if isinstance(value, list):
                if len(value) != 1:
                    raise RerankerError("Local reranker must return one score per pair")
                value = value[0]
            try:
                score = float(value)
            except (TypeError, ValueError) as exc:
                raise RerankerError("Local reranker returned a non-numeric score") from exc
            if not math.isfinite(score):
                raise RerankerError("Local reranker returned a non-finite score")
            normalized.append(score)
        return normalized
