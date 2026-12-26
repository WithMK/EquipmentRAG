"""Runtime profiles for the local Windows launcher. Never load model weights or start an LLM."""
from contextlib import closing
from dataclasses import dataclass
import http.client
import json
from pathlib import Path
import secrets
import tempfile

import yaml

from app.config import DEFAULT_GPU_MIB, load_config, parse_config


@dataclass(frozen=True)
class Preset:
    llm: str
    alias: str
    context: int
    limit: int
    name: str
    device: str = "cuda:0"

    def settings(self, ollama_model=None):
        values = dict(embedding="cuda:0", limit=self.limit, name=self.name, device=self.device,
                      context=self.context, model=ollama_model or self.alias)
        if not ollama_model:
            values.update(output=4096 if self.context >= 32768 else 2048, safety=1024)
        return values


# These are starting points, not measured requirements or a license to replace the serving model.
PRESETS = {
    8: Preset("4B Q4", "Qwen3-4B-Instruct-2507", 8192, 3072, "nano", "cpu"),
    12: Preset("4B Q4", "Qwen3-4B-Instruct-2507", 8192, 4096, "nano"),
    16: Preset("8B Q4", "Qwen3-8B", 16384, 4096, "nano"),
    24: Preset("14B Q4", "Qwen3-14B", 32768, 6144, "base"),
    32: Preset("27B Q5", "Qwen3.8-27B", 32768, 6144, "base"),
}


def detect_gpu():
    """Probe the same logical cuda:0 used by both models, even before the first search."""
    try:
        from torch import cuda
        if not cuda.is_available():
            return None
        free, total = cuda.mem_get_info(0)
        if not 0 <= free <= total or not total:
            return None
        # Some drivers report a little less than the nominal board capacity.
        tier = max((n for n in PRESETS if total >= (n * 1024 - 512) * 2**20), default=None)
        return dict(name=cuda.get_device_name(0), total=total >> 20, free=free >> 20,
                    reserved=cuda.memory_reserved(0) >> 20, recommended=tier)
    except (ImportError, OSError, RuntimeError, AssertionError, ValueError, AttributeError):
        return None


def _get(port, endpoint):
    # Only fixed loopback GETs. Do not follow redirects, proxy settings or browser-supplied URLs.
    try:
        with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=.7)) as conn:
            conn.request("GET", endpoint)
            with conn.getresponse() as response:
                if response.status == 200:
                    raw = response.read(512 * 1024 + 1)
                    if len(raw) <= 512 * 1024:
                        obj = json.loads(raw)
                        if isinstance(obj, dict) and not obj.get("error"):
                            return obj
    except (OSError, ValueError, http.client.HTTPException, RecursionError):
        pass
    return {}


def server_info(provider):
    context = None
    if provider == "llama_cpp":
        rows, key = _get(8000, "/v1/models").get("data"), "id"
        props = _get(8000, "/props").get("default_generation_settings")
        size = props.get("n_ctx") if isinstance(props, dict) else None
        if type(size) is int and size > 0:
            context = size
    else:
        rows, key = _get(11445, "/api/tags").get("models"), "name"
    models = [row[key] for row in rows if isinstance(row, dict) and isinstance(row.get(key), str)
              and 0 < len(row[key]) <= 256] if isinstance(rows, list) else []
    return dict(models=models, context=context)


def ollama_context(options):
    value = options.get("ollama_context_tokens", 8192)
    if type(value) is not int or not 1 <= value <= 1048576:
        raise ValueError("launcher.ollama_context_tokens 설정을 확인하세요.")
    return value


def available(path, profile):
    files = ["config.json", "tokenizer.json"]
    if profile == "base":
        files += ["modules.json", "1_LogitScore/config.json", "chat_template.jinja"]

    def present(name):
        try:
            file = path / name
            return file.is_file() and file.stat().st_size > 0
        except OSError:
            return False

    return all(map(present, files)) and any(map(present, ("model.safetensors", "pytorch_model.bin")))


def _settings(cfg, options):
    llm, search, emb = cfg.llm, cfg.search, cfg.embedding
    result = dict(model=llm.model, embedding=emb.device or "auto", limit=emb.vram_limit_mib or 0,
                  name=search.reranker, device=search.reranker_device or "cuda:0")
    for key in ("embedding", "device"):
        if result[key] == "cuda":
            result[key] = "cuda:0"
    if search.reranker in ("nano", "base") and result["device"].startswith("cuda") and not result["limit"]:
        # A GPU-only reranker also uses this default when BGE runs on CPU.
        result["limit"] = DEFAULT_GPU_MIB
    if llm.provider == "ollama":
        result.update(context=ollama_context(options))
    else:
        result.update(context=llm.context_tokens, output=llm.output_tokens, safety=llm.safety_tokens)
    return result


def _validate(values, provider):
    fields = {"model", "limit", "context", "name", "device", "embedding"}
    if provider == "llama_cpp":
        fields.update(("output", "safety"))
    if not isinstance(values, dict) or set(values) != fields:
        raise ValueError("프로필에 필요한 설정 항목을 확인하세요.")
    if (values["name"] not in ("nano", "base", "off") or
            any(values[k] not in ("cpu", "cuda:0") for k in ("device", "embedding"))):
        raise ValueError("BGE-M3와 리랭커의 실행 장치를 확인하세요.")
    model = values["model"]
    if not isinstance(model, str) or not model.isprintable() or not 0 < len(model) <= 256 or model != model.strip():
        raise ValueError("모델명을 확인하세요.")
    gpu = values["embedding"] != "cpu" or (values["name"] != "off" and values["device"] != "cpu")
    bounds = {"limit": (1, 1048576) if gpu else (0, 0), "context": (1, 1048576),
              "output": (1, 1048576), "safety": (0, 1048576)}
    for k, (low, high) in bounds.items():
        if k in values and (type(values[k]) is not int or not low <= values[k] <= high):
            raise ValueError("메모리 한도와 토큰 수를 확인하세요.")
    if values["context"] <= values.get("output", 0) + values.get("safety", 0):
        raise ValueError("출력 토큰과 여유분을 제외한 입력 공간이 필요합니다.")


def _changes(v, provider, previous):
    changes = {"search": dict(reranker=v["name"], reranker_device=v["device"]),
               "embedding": dict(device=v["embedding"], vram_limit_mib=v["limit"] or None),
               "llm": dict(model=v["model"])}
    if v["embedding"] == "cpu":
        changes["embedding"].update(precision="auto", cpu_fallback=False)
    elif previous["embedding"] in ("cpu", "auto"):
        changes["embedding"].update(precision="float16", cpu_fallback=True)
    if provider == "llama_cpp":
        changes["llm"].update(context_tokens=v["context"], output_tokens=v["output"], safety_tokens=v["safety"])
    else:
        changes["launcher"] = {"ollama_context_tokens": v["context"]}
    return changes


def _patch(original, changes):
    """Patch allowlisted scalar nodes in place, preserving comments, paths, BOM and CRLF."""
    text = original.decode("utf-8-sig")
    newline = "\r\n" if "\r\n" in text else "\n"
    invalid = "runtime.yaml에서 중복 키, 별칭, 복합 설정을 확인하세요."
    if any(isinstance(t, (yaml.AliasToken, yaml.AnchorToken)) for t in yaml.scan(text)):
        raise ValueError(invalid)

    def entries(node):
        if not isinstance(node, yaml.MappingNode):
            raise ValueError(invalid)
        mapping = {k.value: (k, v) for k, v in node.value if isinstance(k, yaml.ScalarNode)}
        if len(mapping) != len(node.value):
            raise ValueError(invalid)
        return mapping

    top = entries(yaml.compose(text, Loader=yaml.SafeLoader))
    expected = yaml.safe_load(text)
    edits = []
    for section, values in changes.items():
        node = top[section][1]
        keys = entries(node)
        added = []
        for key, value in values.items():
            if value is None:
                expected[section].pop(key, None)
            else:
                expected[section][key] = value
            if key not in keys:
                if value is not None:
                    added.append(key + ": " + json.dumps(value))
                continue
            k, v = keys[key]
            if not isinstance(v, yaml.ScalarNode) or v.start_mark.line != v.end_mark.line:
                raise ValueError(invalid)
            if value is None:
                if node.flow_style:
                    raise ValueError(invalid)
                edits.append((k.start_mark.index, v.end_mark.index, ""))
            else:
                edits.append((v.start_mark.index, v.end_mark.index, json.dumps(value)))
        if added:
            if node.flow_style or not node.value:
                raise ValueError(invalid)
            first = node.value[0][0].start_mark
            sep = newline + " " * first.column
            edits.append((first.index, first.index, sep.join(added) + sep))
    for start, end, new in sorted(edits, reverse=True):
        text = text[:start] + new + text[end:]
    if yaml.safe_load(text) != expected:
        raise ValueError("설정 변경 범위를 확인하세요.")
    return text.encode("utf-8-sig" if original.startswith(b"\xef\xbb\xbf") else "utf-8")


class Profiles:
    """The launcher loop is the sole writer. Readers take an immutable snapshot."""

    def __init__(self, path, cfg, raw):
        self.path, self.cfg = path, cfg
        parsed = yaml.safe_load(raw)
        self.current = _settings(cfg, parsed["launcher"])
        self.snapshot = (raw, self.current, secrets.token_hex(12))
        self.models = {
            name: parse_config(parsed, path, reranker=name, resolve_generation=False).search.reranker_model_path
            for name in ("nano", "base")
        }

    def files(self):
        return {name: available(folder, name) for name, folder in self.models.items()}

    def _changed(self, raw):
        try:
            return self.path.is_symlink() or not self.path.is_file() or self.path.read_bytes() != raw
        except OSError:
            return True

    def describe(self):
        raw, saved, revision = self.snapshot
        provider = self.cfg.llm.provider
        ollama = saved["model"] if provider == "ollama" else None
        presets = {n: dict(guide=p.llm, settings=p.settings(ollama)) for n, p in PRESETS.items()}
        return dict(current=self.current, saved=saved, revision=revision, stale=self._changed(raw),
                    provider=provider, presets=presets, gpu=detect_gpu(), server=server_info(provider),
                    reranking=bool(self.cfg.search.reranker_weight),
                    files=dict(self.files(), embedding=available(self.cfg.embedding.model_path, "embedding")))

    def save(self, settings, revision, *, reranker_only=False):
        raw, saved, version = self.snapshot
        if version != revision or self._changed(raw):
            raise ValueError("설정이 변경되었습니다. 페이지를 새로고침하거나 실행기를 다시 시작하세요.")
        provider = self.cfg.llm.provider
        if reranker_only:
            if settings["name"] not in ("nano", "base", "off") or settings["device"] not in ("cpu", "cuda:0"):
                raise ValueError("지원하는 KURE 프로필을 선택하세요.")
            changes = dict(search=dict(reranker=settings["name"], reranker_device=settings["device"]))
            if saved["embedding"] == "cpu":
                # Legacy reranker-only requests can add or remove the last CUDA user.
                gpu_ranker = settings["name"] != "off" and settings["device"] == "cuda:0"
                limit = (saved["limit"] or DEFAULT_GPU_MIB) if gpu_ranker else 0
                if limit != saved["limit"]:
                    settings = dict(settings, limit=limit)
                    changes["embedding"] = {"vram_limit_mib": limit or None}
        else:
            _validate(settings, provider)
            gpu = detect_gpu() if settings["limit"] else None
            if gpu and settings["limit"] > gpu["total"]:
                raise ValueError("RAG 한도가 전체 VRAM보다 큽니다.")
            if provider == "ollama":
                models = server_info(provider)["models"]
                if settings["model"] not in models and (models or settings["model"] != saved["model"]):
                    raise ValueError("Ollama에 설치된 모델을 선택하세요.")
            changes = _changes(settings, provider, saved)
        name = settings["name"]
        if self.cfg.search.reranker == "custom":
            raise ValueError("사용자 지정 경로는 runtime.yaml에서 관리하세요.")
        if name != "off" and not self.files()[name]:
            raise ValueError("선택한 리랭커 파일을 먼저 준비하세요.")
        content = _patch(raw, changes)
        with tempfile.NamedTemporaryFile(dir=self.path.parent, suffix=".yaml", delete=False) as temp:
            staged = Path(temp.name)
        try:
            staged.write_bytes(content)
            checked = load_config(staged, resolve_generation=False)
            next_start = _settings(checked, yaml.safe_load(content)["launcher"])
            if next_start != {**saved, **settings}:
                raise ValueError("프로필 설정을 적용할 수 없습니다. runtime.yaml을 확인하세요.")
            if self._changed(raw):
                raise ValueError("설정 파일이 바뀌었습니다. 다시 시작하세요.")
            staged.replace(self.path)
            self.snapshot = (content, next_start, secrets.token_hex(12))
        finally:
            staged.unlink(missing_ok=True)
