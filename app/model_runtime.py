"""One managed CUDA budget and serialized inference for local retrieval models."""

from __future__ import annotations

from contextlib import nullcontext
import gc
import os
from pathlib import Path
import tempfile
import threading
import weakref
from typing import Any

# Lock ordering: model lock, then GPU. Never call another service under the GPU lock.
_cuda_lock = threading.RLock()
_leases: dict[int, tuple[Any, set[str]]] = {}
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


def _leave(index, role):
    with _cuda_lock:
        stream, roles = _leases[index]
        roles.remove(role)
        if not roles:
            del _leases[index]
            stream.close()


class LocalModelRuntime:
    """Lazy model, adaptive batches and sticky per-model CUDA fallback."""

    def __init__(self, *, role, error, device, precision, batch_size, vram_limit_mib, cpu_fallback):
        self._role = role
        self._error = error
        self._requested_device = self._device = device
        self._precision = precision
        self._batch_size = batch_size
        self._limit = vram_limit_mib
        self._cpu_fallback = cpu_fallback
        self._lock = threading.RLock()
        self._model = self._torch = self._gpu = self._release = None
        self._fallback = None
        self._oom_count = 0
        self._load_count = 0

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _guard(self):
        return _cuda_lock if (self._device or "").startswith("cuda") else nullcontext()

    def _prepare_cuda(self):
        import torch

        cuda = torch.cuda
        if not cuda.is_available():
            return "cuda_unavailable"
        self._torch = torch
        index = int(self._device.split(":")[1]) if ":" in self._device else cuda.current_device()
        self._gpu = index
        if not self._limit:
            return None
        # One embedding and one reranker can share the same process lease.
        # Do not let a second profile of either role allocate another GPU copy.
        if index not in _leases:
            stream = _gpu_lease(index)
            if stream is None:
                self._gpu = None
                return "cuda_busy"
            _leases[index] = (stream, set())
        _, roles = _leases[index]
        if self._role in roles:
            self._gpu = None
            return "cuda_busy"
        roles.add(self._role)
        self._release = weakref.finalize(self, _leave, index, self._role)
        total = cuda.get_device_properties(index).total_memory
        requested = self._limit * 2**20 / total
        getter = getattr(cuda.memory, "get_per_process_memory_fraction", None)
        current = getter(index) if getter else 1.0
        limit = min(requested, _cuda_limits.get(index, 1.0), current)
        if len(roles) == 1 or limit != _cuda_limits.get(index):
            cuda.set_per_process_memory_fraction(limit, index)
        _cuda_limits[index] = limit
        return None

    def _release_gpu(self):
        if self._release:
            self._release()
            self._release = None
        self._gpu = None

    def resource_status(self) -> dict:
        """No model load. CUDA counters are process/device totals, shared by both models."""
        with self._lock, self._guard():
            data = dict(loaded=self.is_loaded, load_count=self._load_count,
                        requested_device=self._requested_device, device=self._device,
                        precision=self._precision if self._gpu is not None else "auto",
                        batch_size=self._batch_size, vram_limit_mib=self._limit,
                        effective_limit_mib=None, oom_count=self._oom_count, fallback=self._fallback)
            if self._gpu is not None:
                cuda, i = self._torch.cuda, self._gpu
                data["gpu_index"] = i
                try:
                    free, total = cuda.mem_get_info(i)
                    data.update(free_mib=free // 2**20, total_mib=total // 2**20,
                                allocated_mib=cuda.memory_allocated(i) // 2**20,
                                reserved_mib=cuda.memory_reserved(i) // 2**20,
                                peak_reserved_mib=cuda.max_memory_reserved(i) // 2**20)
                except (RuntimeError, OSError, ValueError, AssertionError, AttributeError):
                    # Keep the management UI available even if a driver query fails.
                    data["memory_unavailable"] = True
                else:
                    if i in _cuda_limits:
                        data["effective_limit_mib"] = round(_cuda_limits[i] * total / 2**20)
            return data

    def _cuda_oom(self, exc):
        if self._gpu is None:
            return False
        return isinstance(exc, self._torch.cuda.OutOfMemoryError) or "cuda out of memory" in str(exc).lower()

    def _use_cpu(self, reason):
        if not self._cpu_fallback:
            if self._model is None:
                self._release_gpu()
            raise self._error(f"{self._role} failed ({reason}); CPU fallback disabled")
        self._model = None
        if self._gpu is not None:
            gc.collect()
            self._torch.cuda.empty_cache()
        self._release_gpu()
        self._device = "cpu"
        self._fallback = reason

    def _load_model(self, path: Path):
        raise NotImplementedError

    def load(self) -> None:
        with self._lock:
            if self.is_loaded:
                return
            path = self._model_path.resolve()
            if not path.is_dir():
                raise self._error(f"Local {self._role} model directory not found: {path}")
            while True:
                with self._guard():
                    try:
                        reason = self._prepare_cuda() if (self._device or "").startswith("cuda") else None
                        if not reason:
                            self._model = self._load_model(path)
                            self._load_count += 1
                            return
                    except self._error:
                        self._release_gpu()
                        raise
                    except Exception as exc:
                        if not self._cuda_oom(exc):
                            self._release_gpu()
                            raise self._error(f"Unable to load local {self._role} model: {path}") from exc
                        self._oom_count += 1
                        reason = "cuda_load_oom"
                    # The exception traceback may retain an incomplete model until this point.
                    self._use_cpu(reason)

    def _infer(self, count, operation, message, oom_reason, *args):
        with self._lock:
            while True:
                self.load()
                with self._guard():
                    try:
                        return operation(*args)
                    except self._error:
                        raise
                    except Exception as exc:
                        if not self._cuda_oom(exc):
                            raise self._error(message) from exc
                    self._oom_count += 1
                    actual = min(self._batch_size, count)
                    if actual > 1:
                        self._batch_size = actual // 2
                        self._torch.cuda.empty_cache()
                    else:
                        self._use_cpu(oom_reason)
