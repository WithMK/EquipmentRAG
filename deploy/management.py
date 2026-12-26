"""Single-user launcher management. HTTP handlers enqueue work for the existing folder loop."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import re
import secrets
import tempfile
import threading
import time

import yaml

from app.config import load_config
from app.evaluation import EvaluationError
from app.ingestion import validate_upload
from app.operations import ApiRequestError
from app.quality import GUIDANCE
from app.quality_run import run, share_report
from app.retrieval.reranker import LocalCrossEncoderReranker

FOLDERS = {"work": "01_Work", "equipment": "02_Equipment", "reference": "03_Reference"}
ACTIONS = {
    "open": (), "status": (), "resources": (), "preview": (), "scan": (), "reindex": (),
    "upload": ("domain", "filename", "content_base64"),
    "document": ("id", "version", "operation"),
    "profile": ("name", "device"), "evaluate": ("mode", "dataset"),
}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _ticket(state, secret):
    return state / ("launch-" + hashlib.sha256(secret.encode()).hexdigest() + ".grant")


def launch_url(url, state):
    """Put a short-lived, single-use nonce in the fragment. It never enters HTTP request URLs."""
    for file in state.glob("launch-*.grant"):
        try:
            if time.time() - file.stat().st_mtime > 90:
                file.unlink(missing_ok=True)
        except OSError:
            continue
    secret = secrets.token_hex(32)
    _ticket(state, secret).touch(exist_ok=False)
    return url + "/ui/#launch=" + secret


def _ram():
    try:
        if os.name == "nt":
            import ctypes
            class Memory(ctypes.Structure):
                _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                            ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
                            ("rest", ctypes.c_uint64 * 5)]
            info = Memory()
            info.length = ctypes.sizeof(info)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
                return dict(total=info.total >> 20, free=info.available >> 20)
        else:
            data = dict(re.findall(r"^(MemTotal|MemAvailable):\s+(\d+)", Path("/proc/meminfo").read_text(), re.M))
            return dict(total=int(data["MemTotal"]) // 1024, free=int(data["MemAvailable"]) // 1024)
    except (OSError, KeyError, ValueError, AttributeError):
        pass
    return None


def _available(path, profile):
    files = ["config.json", "tokenizer.json"]
    if profile == "base":
        files += ["modules.json", "1_LogitScore/config.json", "chat_template.jinja"]
    return (all((path / name).is_file() for name in files)
            and any((path / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")))


def _save_profile(path, original, name, device):
    """Replace only two scalar nodes. Preserve comments, path bindings and line endings."""
    if path.is_symlink() or path.read_bytes() != original:
        raise ValueError("설정 파일이 바뀌었습니다. 재시작 후 다시 확인하세요.")
    text = original.decode("utf-8-sig")
    node = yaml.compose(text, Loader=yaml.SafeLoader)
    search = next(v for k, v in node.value if k.value == "search")
    values = {"reranker": name, "reranker_device": device}
    fields = [(k.value, v) for k, v in search.value if k.value in values]
    if (len(fields) != 2 or len(dict(fields)) != 2 or any(not isinstance(v, yaml.ScalarNode) for _, v in fields)
            or any(isinstance(t, (yaml.AliasToken, yaml.AnchorToken)) for t in yaml.scan(text))):
        raise ValueError("runtime.yaml의 search에 reranker와 reranker_device를 직접 지정하세요.")
    expected = yaml.safe_load(text)
    expected["search"].update(values)
    for key, value in reversed(fields):
        text = text[:value.start_mark.index] + json.dumps(values[key]) + text[value.end_mark.index:]
    if yaml.safe_load(text) != expected:
        raise ValueError("설정 변경 범위를 확인하세요.")
    content = text.encode("utf-8-sig" if original.startswith(b"\xef\xbb\xbf") else "utf-8")
    # Keep the same parent when validating so relative paths resolve exactly as on restart.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".yaml", delete=False) as temp:
        staged = Path(temp.name)
    try:
        staged.write_bytes(content)
        check = load_config(staged, resolve_generation=False)
        if check.search.reranker != name or check.search.reranker_device != device:
            raise ValueError("모델 설정을 확인하세요.")
        if path.read_bytes() != original:
            raise ValueError("설정 파일이 바뀌었습니다. 다시 시작하세요.")
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return content


class Management:
    def __init__(self, launcher, application):
        self.local = launcher
        self.app = application
        self.cfg = launcher.CFG
        self.namespace = launcher.ROUTE.rsplit("/", 1)[1]
        self.key = secrets.token_hex(32)
        self.lock = threading.Lock()
        self.pending = None
        self.job = {"busy": False}
        self.last_job = None
        self.preview = self.quality = None
        self.path = launcher.ROOT / "config/runtime.yaml"
        self.original = self.path.read_bytes()
        self.saved = self._selection(self.cfg.search)
        # Keep one shared instance even before the first interactive search.
        self.reranker = LocalCrossEncoderReranker.shared(self.cfg)

    @staticmethod
    def _selection(search):
        return {"name": search.reranker, "device": search.reranker_device or "cuda:0"}

    def authorize(self, action, header):
        token = header.removeprefix("Bearer ")
        valid = header.startswith("Bearer ") and re.fullmatch("[0-9a-f]{64}", token)
        if valid and action == "open":
            file = _ticket(self.local.STATE, token)
            try:
                valid = not file.is_symlink() and 0 <= time.time() - file.stat().st_mtime <= 90
                file.unlink()
            except OSError:
                valid = False
        elif valid:
            valid = hmac.compare_digest(self.key, token)
        if not valid:
            raise ApiRequestError("Start.bat으로 관리 화면을 다시 열어 주세요.", status=401)

    def request(self, action, payload):
        if action not in ACTIONS or set(payload) != set(ACTIONS[action]):
            raise ApiRequestError("관리 요청 항목을 확인하세요.")
        if action == "open":
            return {"session": self.key}
        if action == "status":
            return self.status()
        if action == "resources":
            return self.resources()
        with self.lock:
            if self.pending or self.job["busy"]:
                raise ApiRequestError("진행 중인 작업이 끝난 뒤 다시 시도하세요.", status=409)
            self.pending = (action, payload)
            self.job = dict(id=secrets.token_hex(8), action=action, busy=True, done=0, total=0)
            return self.job

    def _rows(self):
        return [d for d in self.app.ingestion.store.list(self.namespace)
                if d["project"] == self.local.PROJECT and d["equipment"] == self.cfg.equipment.name
                and d["status"] != "deleted"
                and (not d.get("source_key") or d["source_key"].startswith("watch:domains:"))]

    def status(self):
        rows = self._rows()
        fields = ("id", "version", "filename", "size", "status", "updated_at", "chunks", "error",
                  "desired_state", "manual_excluded", "index_consistent", "blocks_search")
        docs = [dict({k: d[k] for k in fields if k in d}, domain=d.get("metadata", {}).get("domain", ""),
                     revision=d.get("metadata", {}).get("revision", ""),
                     document_status=d.get("metadata", {}).get("document_status", "")) for d in rows]
        file = self.local.STATE / "summary.json"
        summary = json.loads(file.read_text(encoding="utf8")) if file.exists() else {}
        job = self.job.copy()
        if job.get("busy") and job["action"] != "evaluate":
            remaining = sum(d["status"] in ("queued", "indexing") for d in docs)
            job["done"] = max(0, job["done"] - remaining)
        return dict(documents=docs, counts=dict(Counter(d["status"] for d in rows)),
                    project=self.local.PROJECT, interval=self.local.INTERVAL, job=job, last_job=self.last_job, quality=self.quality,
                    preview=self.preview, last_scan=summary.get("observed_at"), errors=summary.get("errors", [])[:20])

    def resources(self):
        result = self.app.dispatch("GET", "/v1/resources")[1]
        result.update(ram=_ram(), usage=self.app.last_usage, llm_name=self.cfg.llm.model,
                      current=self._selection(self.cfg.search), saved=self.saved,
                      available={p: _available(load_config(self.path, reranker=p, resolve_generation=False)
                                              .search.reranker_model_path, p) for p in ("nano", "base")})
        return result

    def progress(self, done, total):
        self.job = dict(self.job, done=done, total=total)

    def sync(self, force=False, reindex=False):
        """Launcher scans and console jobs always run on the same thread."""
        with self.lock:
            if self.pending:
                # A request arrived during folder inspection. Process it first next tick.
                return None
            self.job = dict(id=secrets.token_hex(8), busy=True, action="auto", done=0, total=0)
        try:
            return self.local.scan(self.app, force, reindex, progress=self.progress)
        finally:
            self.job = dict(self.job, busy=False)

    def process(self):
        with self.lock:
            if not self.pending:
                return False
            action, payload = self.pending
            self.pending = None
        error = ""
        try:
            self._execute(action, payload)
        except (ValueError, EvaluationError) as exc:
            error = str(exc)[:500]
        except Exception:
            logging.exception("Management job %s", action)
            error = "처리하지 못했습니다. 서버 로그와 폴더 상태를 확인하세요."
        with self.lock:
            self.job = self.last_job = dict(self.job, busy=False, error=error, finished=_now())
        return True

    def _execute(self, action, data):
        if action == "preview":
            self.preview = None
            self.preview = self.local.inspect_folder(True)
            if self.preview["errors"]:
                raise ValueError(self.preview["errors"][0])
            return
        if action == "profile":
            self._profile(data)
            return
        if action == "evaluate":
            self.quality = None
            self.quality = self._evaluate(**data)
            return
        self.preview = None
        if action == "upload":
            self._upload(**data)
        if action == "document":
            self._document(**data)
            return
        report = self.local.scan(self.app, True, action == "reindex", progress=self.progress)
        self.local.write_report(self.local.STATE / "summary.json", report)
        if report["errors"]:
            raise ValueError(report["errors"][0])

    def _profile(self, data):
        name, device = data["name"], data["device"]
        if (name not in ("nano", "base", "off") or device not in ("cpu", "cuda:0")
                or self.cfg.search.reranker == "custom"):
            raise ValueError("지원하는 KURE 프로필을 선택하세요.")
        if name != "off":
            config = load_config(self.path, resolve_generation=False, reranker=name)
            if not _available(config.search.reranker_model_path, name):
                raise ValueError("선택한 모델의 로컬 파일을 먼저 준비하세요.")
        self.original = _save_profile(self.path, self.original, name, device)
        self.saved = data.copy()

    def _upload(self, domain, filename, content_base64):
        if domain not in tuple(FOLDERS):
            raise ValueError("문서 영역을 선택하세요.")
        name, body, _, _, _ = validate_upload(dict(filename=filename, content_base64=content_base64,
                                                  project=self.local.PROJECT, equipment=self.cfg.equipment.name))
        root = self.local.DOCS
        folder = root / FOLDERS[domain]
        if root.is_symlink() or root.is_junction() or not root.is_dir():
            raise ValueError("문서 폴더를 확인하세요.")
        folder.mkdir(exist_ok=True)
        if folder.is_symlink() or folder.is_junction() or folder.resolve().parent != root:
            raise ValueError("연결된 폴더에는 추가할 수 없습니다.")
        target = folder / name
        if folder.name.casefold() in {v.casefold() for v in self.cfg.document.exclude_directories}:
            raise ValueError("감시 대상에서 제외된 폴더입니다.")
        if name.startswith("~$") or any(p.name.casefold() == name.casefold() for p in folder.iterdir()):
            raise ValueError("같은 이름의 파일이 있거나 임시 파일입니다. 파일명을 확인하세요.")
        # Publish complete bytes without replacing an existing file, even on a name race.
        with tempfile.TemporaryDirectory(prefix=".upload-", dir=folder) as tmp:
            temp = Path(tmp) / "upload"
            temp.write_bytes(body)
            os.link(temp, target)

    def _document(self, id, version, operation):
        rows = [d for d in self._rows() if d["id"] == id and d["version"] == version]
        if not rows or type(version) is not int or operation not in ("exclude", "restore", "retry", "reindex"):
            raise ValueError("문서 상태가 바뀌었습니다. 목록을 새로고침하세요.")
        if operation in ("restore", "reindex"):
            if (operation == "restore") != (rows[0]["desired_state"] == "excluded"):
                raise ValueError("문서 상태를 확인하세요.")
            report = self.local.scan(self.app, force=True, reindex=True, target=(id, version), progress=self.progress)
            if report["errors"]:
                raise ValueError(report["errors"][0])
            return
        store = self.app.ingestion.store
        self.progress(0, 1)
        with self.app._request_lock:
            if operation == "retry":
                store.retry(self.namespace, id, version)
            else:
                store.action(self.namespace, id, version, operation, manual=True)
        self.app.ingestion.wake.set()
        self.progress(1, 1)
        deadline = time.monotonic() + 3600
        while not (self.local.STATE / "stop.request").exists() and time.monotonic() < deadline:
            current = next(d for d in self._rows() if d["id"] == id)
            if current["status"] not in ("queued", "indexing"):
                if current["status"] == "failed":
                    raise ValueError(current["error"])
                return
            time.sleep(.2)
        raise ValueError("문서 상태 확인을 중단했습니다.")

    def _evaluate(self, mode, dataset):
        def progress(profile, done, total):
            if (self.local.STATE / "stop.request").exists():
                raise ValueError("종료 요청으로 평가를 중단했습니다.")
            self.progress(modes.index(profile) * total + done, total * len(modes))

        if mode == "demo":
            from examples.phase7.demo import IDENTIFIERS, lab
            modes = ("lexical",)
            with lab(identifiers=True) as cfg:
                report = run(cfg, IDENTIFIERS, modes=modes, progress=progress)
        else:
            if mode not in ("configured", "compare") or not isinstance(dataset, str):
                raise ValueError("평가 방식과 문항을 확인하세요.")
            if len(dataset.encode("utf-8")) > 512 * 1024:
                raise ValueError("평가 파일은 512 KiB 이하여야 합니다.")
            if not 0 < len(dataset.splitlines()) <= 100:
                raise ValueError("현장 평가 문항은 1~100줄의 JSONL로 준비하세요.")
            if any(r["status"] in {"queued", "indexing", "failed"} for r in self._rows()):
                raise ValueError("문서 색인이 완료된 후 평가하세요.")
            modes = ("hybrid", "reranked") if mode == "compare" else ("configured",)
            with tempfile.TemporaryDirectory(dir=self.local.STATE) as folder:
                cases = Path(folder) / "cases.jsonl"
                cases.write_text(dataset, encoding="utf-8")
                report = run(self.cfg, cases, modes=modes, progress=progress)
        failures = [{"mode": name, "case": r["id"], "reasons": [GUIDANCE[s] for s in r["diagnostics"]]}
                    for name, profile in report["profiles"].items() for r in profile["cases"] if r["reasons"]]
        return dict(mode=mode, summary=share_report(report), failures=failures, finished=_now())
