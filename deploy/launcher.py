"""Loopback Windows launcher. All mutable data belongs to an external runtime."""
import base64
import hashlib
import json
import logging
import re
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser

import yaml

SOURCE = Path(__file__).resolve().parents[1]
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def configure(root):
    from app.config import load_config
    global ROOT, STATE, DOCS, URL, OLLAMA, ROUTE, PROJECT, PORT, INTERVAL, CFG
    ROOT = Path(root).resolve()
    if ROOT.is_relative_to(SOURCE):
        raise ValueError("Keep the runtime outside the checkout")
    path = ROOT / "config/runtime.yaml"
    CFG = load_config(path)
    options = yaml.safe_load(path.read_text(encoding="utf-8"))["launcher"]
    namespace = options["namespace"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", namespace):
        raise ValueError("Invalid namespace")
    PROJECT = options["project"]
    PORT = int(options.get("port", 18765))
    INTERVAL = int(options.get("scan_seconds", 15))
    if not PROJECT.strip() or INTERVAL < 1 or not 1 <= PORT <= 65535:
        raise ValueError("Invalid launcher options")
    if CFG.generation_root or CFG.read_access or not CFG.document or not CFG.document.enabled:
        raise ValueError("Use a dedicated managed document instance without published generations")
    if CFG.llm.provider == "llama_cpp":
        if CFG.llm.base_url != "http://127.0.0.1:8000/v1" or PORT == 8000:
            raise ValueError("Expected external loopback llama-server on port 8000")
    elif CFG.llm.base_url != "http://127.0.0.1:11445/api" or PORT == 11445:
        raise ValueError("Expected dedicated loopback Ollama on port 11445")
    for target in (CFG.chromadb.path, CFG.search.lexical_path, CFG.logging.path,
                   ROOT / "db/ingestion", ROOT / "state", ROOT / "logs", ROOT / "cache"):
        if target and (not target.resolve().is_relative_to(ROOT) or target.resolve().is_relative_to(SOURCE)):
            raise ValueError("Database and log paths must stay inside the runtime")
    STATE = ROOT / "state"
    DOCS = ROOT / "documents"
    if not DOCS.is_dir() or DOCS.is_symlink() or DOCS.is_junction():
        raise ValueError("Missing or linked documents directory")
    for directory in (STATE, ROOT / "logs"):
        directory.mkdir(exist_ok=True)
    ROUTE = "/v1/ingestion/" + namespace
    URL = f"http://127.0.0.1:{PORT}"
    OLLAMA = "http://127.0.0.1:11445"


def read_url(url):
    with LOCAL.open(url, timeout=3) as response:
        return json.load(response)


def write_report(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def watched_files():
    """Keep existing loose files. Recurse only into deliberately named domains."""
    from app.knowledge import FOLDERS
    from app.ingestion import EXTENSIONS

    def fail(error):
        raise error  # An unreadable subtree is not a request to remove its files.

    if not DOCS.is_dir() or DOCS.is_symlink() or DOCS.is_junction():
        raise RuntimeError("documents 폴더를 확인하세요.")
    excluded = {s.casefold() for s in CFG.document.exclude_directories}
    for directory, names, files in os.walk(DOCS, onerror=fail):
        root = Path(directory)
        names[:] = [name for name in names if (root != DOCS or name.casefold() in FOLDERS)
                    and not name.startswith(".") and name.casefold() not in excluded
                    and not (root / name).is_symlink() and not (root / name).is_junction()]
        for name in files:
            path = root / name
            if (not name.startswith((".", "~$")) and not path.is_symlink() and path.is_file()
                    and (path.suffix.lower() in EXTENSIONS or name.endswith(".metadata.yaml"))):
                yield path


def watched_documents():
    from app.ingestion import EXTENSIONS
    from app.knowledge import document_metadata, folder_domain, managed_metadata
    from app.models.document_models import DocumentSourceFile
    from app.ownership import conflicts
    from app.parsers.document_scanner import DocumentScanner

    entries, sources = {}, []
    for path in sorted(watched_files()):
        if path.suffix.lower() not in EXTENSIONS:
            continue
        rel = path.relative_to(DOCS).as_posix()
        domain = folder_domain("", rel)
        key = rel.casefold()
        metadata = {}
        if domain:
            key = "watch:domains:" + hashlib.sha256(key.encode()).hexdigest()
            sidecar = DocumentScanner._load_sidecar(path)
            for field, binding in (("equipment", CFG.equipment.name), ("project", PROJECT)):
                if field in sidecar and sidecar.pop(field) != binding:
                    raise ValueError(f"Wrong {field} in {rel}")
            metadata = managed_metadata(document_metadata(domain, rel, b"", sidecar))
            sources.append(DocumentSourceFile(path, rel, PROJECT, "", "", "", metadata))
        if key in entries:
            raise ValueError(f"Duplicate document path: {rel}")
        entries[key] = (path, rel, metadata)
    issues = conflicts(sources, CFG.equipment.name, versioned=True)
    if issues:
        raise ValueError(f"Document revision conflict: {issues}")
    return entries


def scan(application, force=False):
    from app.ingestion import MAX_FILE_BYTES
    from app.knowledge import document_metadata, managed_metadata

    def api(path, data=None):
        return application.dispatch("GET" if data is None else "POST", ROUTE + path,
                                    data, "Bearer " + application.ingestion_key)[1]

    def action(item, name):
        return api(f"/documents/{item['id']}/{name}", {"version": item["version"]})

    def wait_idle():
        deadline = time.monotonic() + 3600
        while True:
            summary = api("/summary")
            if not (summary["counts"]["queued"] or summary["counts"]["indexing"]):
                return summary
            if time.monotonic() > deadline or (STATE / "stop.request").exists():
                raise RuntimeError("Index wait interrupted")
            time.sleep(0.5)

    wait_idle()
    items = {d.get("source_key") or d["filename"].casefold(): d for d in api("/documents")["documents"]
             if not d.get("source_key") or d["source_key"].startswith("watch:domains:")}
    found, errors = watched_documents(), []
    submitted = 0
    # Retire old editions before publishing a replacement.
    for key, (path, rel, metadata) in sorted(found.items(), key=lambda pair: pair[1][2].get("is_latest", True)):
        old = items.get(key)
        try:
            before = path.stat()
            if not 0 < before.st_size <= MAX_FILE_BYTES:
                raise ValueError("파일 크기는 1바이트~10 MiB여야 합니다.")
            content = path.read_bytes()
            if before.st_mtime_ns != path.stat().st_mtime_ns or len(content) != before.st_size:
                raise ValueError("저장 중입니다. 다시 시도하세요.")
            if old and (old["project"] != PROJECT or old["equipment"] != CFG.equipment.name):
                raise ValueError("Document belongs to another project")
            if metadata:
                metadata = managed_metadata(document_metadata(metadata["domain"], rel, content, metadata))
            if old and old["sha256"] == hashlib.sha256(content).hexdigest() and old.get("metadata", {}) == metadata:
                if old["desired_state"] == "excluded":
                    action(old, "restore")
                    submitted += 1
                    continue
                if force and old["status"] == "failed":
                    action(old, "retry")
                    submitted += 1
                continue
            uploaded = api("/documents", {"filename": path.name, "project": PROJECT,
                "source_key": key if metadata else "", "metadata": metadata,
                "version": old["version"] if old else 0,
                "content_base64": base64.b64encode(content).decode("ascii")})
            if uploaded["desired_state"] == "excluded":
                wait_idle()
                action(uploaded, "restore")
            submitted += 1
        except Exception as exc:
            errors.append(f"{rel} - {exc}")
    for key, old in items.items():
        if (key not in found and old["project"] == PROJECT and old["equipment"] == CFG.equipment.name
                and old["desired_state"] == "active"):
            action(old, "exclude")
            submitted += 1
    report = wait_idle()
    rows = api("/documents")["documents"]
    for d in rows:
        if d["status"] == "failed":
            errors.append(f"{d['filename']} - {d['error']}")
    report.update(submitted=submitted, errors=errors)
    return report


def run_server():
    from app.api import ApiApplication, EquipmentRagHttpServer
    from app.document_indexer import IncrementalDocumentIndexer
    from app.rag_service import LocalEmbeddingService, DocumentRetriever, SemanticCodeSearch, RagService
    cfg = CFG
    embedding = LocalEmbeddingService.shared(cfg.embedding)

    def service(config, source_type):
        return RagService(config, source_type=source_type,
                          code_search=SemanticCodeSearch(config, embedding=embedding),
                          document_search=DocumentRetriever(config, embedding=embedding))

    application = ApiApplication(cfg, service_factory=service, ingestion_root=ROOT / "db/ingestion",
                                 ingestion_key=secrets.token_urlsafe(32),
                                 ingestion_indexer=IncrementalDocumentIndexer(cfg, embedding=embedding))
    with EquipmentRagHttpServer(("127.0.0.1", PORT), application) as server:
        application.ingestion.start()
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            previous = None
            next_check = 0
            while not (STATE / "stop.request").exists():
                requests = list(STATE.glob("index-*.request"))
                if requests or time.monotonic() >= next_check:
                    try:
                        stamp = sorted((p.relative_to(DOCS).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
                                       for p in watched_files())
                        if requests or stamp != previous:
                            report = scan(application, bool(requests))
                            previous = stamp if not report["errors"] else None
                        else:
                            continue
                    except Exception as exc:
                        logging.exception("Folder scan")
                        report = {"errors": [str(exc)]}
                    finally:
                        next_check = time.monotonic() + INTERVAL
                    write_report(STATE / "summary.json", report)
                    for req in requests:
                        write_report(req.with_suffix(".json"), report)
                        req.unlink(missing_ok=True)
                time.sleep(0.5)
        finally:
            server.shutdown()
            application.ingestion.close()


def serve():
    import msvcrt
    with (STATE / "service.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        (STATE / "stop.request").unlink(missing_ok=True)
        if CFG.llm.provider == "llama_cpp":
            # The operator owns llama-server. Never launch or stop a second LLM.
            pid = STATE / "service.pid"
            pid.write_text(str(os.getpid()))
            try:
                run_server()
            finally:
                pid.unlink(missing_ok=True)
                (STATE / "stop.request").unlink(missing_ok=True)
            return
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 11445))
        binary = Path(os.environ["LOCALAPPDATA"]) / "Programs/Ollama/ollama.exe"
        env = dict(os.environ, OLLAMA_HOST="127.0.0.1:11445",
                   OLLAMA_MODELS=str(ROOT / "models/ollama"), OLLAMA_NO_CLOUD="1",
                   OLLAMA_CONTEXT_LENGTH="8192", OLLAMA_NUM_PARALLEL="1")
        with open("logs/ollama.log", "ab") as log:
            model = subprocess.Popen([str(binary) if binary.is_file() else shutil.which("ollama.exe"), "serve"],
                                     env=env, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                                     creationflags=HIDDEN)
        try:
            (STATE / "ollama.pid").write_text(str(model.pid))
            (STATE / "service.pid").write_text(str(os.getpid()))
            for _ in range(60):
                if model.poll() is not None:
                    raise RuntimeError("Ollama startup failed")
                try:
                    tags = read_url(OLLAMA + "/api/tags")["models"]
                    if not any(t["name"] == CFG.llm.model for t in tags):
                        raise RuntimeError("Local model missing")
                    break
                except OSError:
                    time.sleep(0.5)
            else:
                raise RuntimeError("Ollama timeout")
            run_server()
        finally:
            if model.poll() is None:
                model.terminate()
                model.wait(15)
            for name in ("ollama.pid", "service.pid", "stop.request"):
                (STATE / name).unlink(missing_ok=True)


def online():
    try:
        health = read_url(URL + "/health")
    except OSError:
        return False
    from app import __version__
    if (health.get("equipment") != CFG.equipment.name or health.get("release_version") != __version__
            or not (STATE / "service.pid").is_file()):
        raise RuntimeError(f"{PORT} 포트가 다른 서비스에서 사용 중입니다.")
    return True


def main(command):
    if command == "serve":
        serve()
        return
    if command == "stop":
        if online():
            (STATE / "stop.request").touch()
            for _ in range(360):
                if not (STATE / "service.pid").exists():
                    break
                time.sleep(0.5)
            else:
                raise RuntimeError("종료 대기 시간을 초과했습니다.")
        print("EquipmentRAG 종료")
        return
    if command not in ("start", "index"):
        raise ValueError(command)
    if not online():
        print("EquipmentRAG 시작 중...", flush=True)
        with open("logs/server.log", "ab") as log:
            proc = subprocess.Popen([sys.executable, "-I", "-u", "-X", "utf8", __file__, "serve"],
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=log, creationflags=HIDDEN)
        for _ in range(90):
            if online():
                break
            if proc.poll() is not None:
                raise RuntimeError("서버 시작 실패. logs/server.log 및 logs/ollama.log를 확인하세요.")
            time.sleep(0.5)
        else:
            raise RuntimeError("서버 시작 시간 초과")
    print(URL + "/ui/")
    if command == "start":
        if "--no-browser" not in sys.argv:
            webbrowser.open(URL + "/ui/")
        return
    print("문서 등록 및 자동 색인 확인 중...", flush=True)
    req = STATE / ("index-" + secrets.token_hex(8) + ".request")
    reply = req.with_suffix(".json")
    req.touch()
    while not reply.exists():
        time.sleep(1)
        if not online() and not reply.exists():
            raise RuntimeError("서버가 종료되었습니다.")
    report = json.loads(reply.read_text(encoding="utf-8"))
    reply.unlink()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["errors"] or report.get("needs_indexing"):
        raise SystemExit(1)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(SOURCE))
    configure(os.environ["EQUIPMENT_RAG_HOME"])
    os.chdir(ROOT)
    os.environ.update(HF_HOME=str(ROOT / "cache/hf"), HF_HUB_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", ANONYMIZED_TELEMETRY="False",
                      HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false",
                      NO_PROXY="localhost,127.0.0.1", OMP_NUM_THREADS="5", MKL_NUM_THREADS="5")
    main(sys.argv[1])
