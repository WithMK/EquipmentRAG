"""Loopback-first JSON API for local EquipmentRAG integrations."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
import ipaddress
import json
import os
import hmac
import threading
from collections.abc import Callable, Mapping
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

from app import __version__
from app.access import AccessDenied, Readers, constrain, in_scope
from app.agent_context import Budget, EvidenceCache, evidence_item, select_context
from app.agent_verification import verify_answer
from app.config import AppConfig, ConfigError, load_config
from app.evidence import supporting_hits
from app.retrieval.terms import expand_aliases
from app.retrieval.reranker import LocalCrossEncoderReranker
from app.index_guard import check_read
from app.knowledge import DOMAINS, preferences, policy_warnings
from app.operations import ApiRequestError, PublicationLock, WorkPool
from app.embedding.embedding_service import LocalEmbeddingService
from app.llm.base import ChatMessage, LlmError
from app.llm.factory import create_llm_client
from app.rag_service import RagAnswer, RagError, RagService, RagSource, UnifiedSearchFilters
from app.retrieval.document_retriever import DocumentSearchFilters
from app.search import CodeSearchFilters
from app.ingestion import IngestionError, IngestionWorker, MAX_BODY_BYTES


_MAX_REQUEST_BYTES = 1_048_576
_MAX_CONVERSATION_MESSAGES = 20
_SOURCE_TYPES = {"code", "document", "all"}
_WEB_ROOT = Path(__file__).with_name("web")
_STATIC_ROUTES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/ui": ("index.html", "text/html; charset=utf-8"),
    "/ui/": ("index.html", "text/html; charset=utf-8"),
    "/assets/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/assets/profiles.js": ("profiles.js", "text/javascript; charset=utf-8"),
    "/assets/diagnostics.js": ("diagnostics.js", "text/javascript; charset=utf-8"),
    "/assets/manage.js": ("manage.js", "text/javascript; charset=utf-8"),
    "/assets/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
_CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "connect-src 'self'; "
    "img-src 'self' data:; "
    "style-src 'self'; "
    "script-src 'self'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'; "
    "form-action 'self'"
)


class RetrievalService(Protocol):
    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        filters: object = None,
    ) -> tuple[RagSource, ...]: ...

    def ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        filters: object = None,
        temperature: float = 0.1,
        max_tokens: int | None = None,
        conversation: tuple[ChatMessage, ...] = (),
        retrieval_query: str | None = None,
    ) -> RagAnswer: ...


ServiceFactory = Callable[[AppConfig, str], RetrievalService]


class ApiApplication:
    """Validate JSON requests and invoke cached source-specific RAG services."""

    def __init__(
        self,
        config: AppConfig,
        *,
        service_factory: ServiceFactory | None = None,
        ingestion_root: Path | None = None,
        ingestion_key: str = "",
        ingestion_indexer=None,
    ) -> None:
        self._config = config
        self._readers = Readers(config, ingestion_key)
        self._service_factory = service_factory or (
            lambda value, source_type: RagService(value, source_type=source_type)
        )
        self._services: dict[str, RetrievalService] = {}
        self._service_lock = threading.Lock()
        self._request_lock = PublicationLock()
        self._evidence = EvidenceCache()
        self._work = WorkPool()
        self.last_usage = None
        self.ingestion = None
        self.ingestion_key = ingestion_key
        if ingestion_root is not None:
            if config.generation_root:
                raise ApiRequestError("Published generations cannot accept uploads")
            if len(ingestion_key) < 24:
                raise ApiRequestError('EQUIPMENT_RAG_INGESTION_KEY must contain at least 24 characters')
            if not config.document or not config.document.enabled:
                raise ApiRequestError('Document indexing must be enabled')
            self.ingestion = IngestionWorker(config, ingestion_root, indexer=ingestion_indexer, request_lock=self._request_lock)

    def authorize_ingestion(self, path, authorization):
        if not urlsplit(path).path.startswith('/v1/ingestion/'):
            return
        if self.ingestion is None:
            raise ApiRequestError('Document ingestion is disabled', status=404)
        if not hmac.compare_digest(authorization.encode(), ('Bearer ' + self.ingestion_key).encode()):
            raise ApiRequestError('Ingestion authentication required', status=401)

    def _check_index_consistency(self, source_type, filters):
        for kind in ("code", "document") if source_type == "all" else (source_type,):
            check_read(self._config, kind, lambda message: ApiRequestError(message, status=503))
        if self.ingestion is not None and source_type != 'code':
            document_filters = filters.document if isinstance(filters, UnifiedSearchFilters) else filters
            if self.ingestion.store.search_blocked(document_filters):
                raise ApiRequestError('Document index recovery required; retry failed uploads in this search scope', status=503)

    def dispatch(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
        authorization: str = "",
        request_id: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        route = urlsplit(path).path.rstrip("/") or "/"
        if route.startswith('/v1/ingestion/'):
            self.authorize_ingestion(path, authorization)
            parts = route.split('/')
            try:
                if len(parts) == 5 and parts[4] == 'summary' and method == 'GET':
                    return 200, self.ingestion.store.summary(parts[3])
                if len(parts) == 5 and parts[4] == 'documents':
                    namespace = parts[3]
                    if method == 'GET':
                        return 200, {'documents': self.ingestion.store.list(namespace)}
                    if method == 'POST':
                        if isinstance(payload, dict) and not payload.get('equipment'):
                            payload = {**payload, 'equipment': self._config.equipment.name}
                        data = self.ingestion.store.submit(namespace, payload)
                        self.ingestion.wake.set()
                        return 202, data
                if len(parts) == 7 and parts[4] == 'documents' and parts[6] in {'retry', 'exclude', 'restore', 'delete', 'reindex'} and method == 'POST':
                    if not isinstance(payload, Mapping) or set(payload) != {'version'}:
                        raise IngestionError('version is required')
                    with self._request_lock:
                        if parts[6] == 'retry':
                            data = self.ingestion.store.retry(parts[3], parts[5], payload['version'])
                        else:
                            data = self.ingestion.store.action(parts[3], parts[5], payload['version'], parts[6])
                    self.ingestion.wake.set()
                    return 202, data
                raise IngestionError('Ingestion endpoint not found', 404)
            except IngestionError as exc:
                raise ApiRequestError(str(exc), status=exc.status) from exc
        if route == "/v1/resources" and method == "GET" and not self._config.read_access:
            llm = self._config.llm
            reranker = LocalCrossEncoderReranker.shared(self._config)
            return 200, {
                "reranker": reranker.resource_status() if reranker else None,
                "embedding": LocalEmbeddingService.shared(self._config.embedding).resource_status(),
                "llm": (dict(context_tokens=llm.context_tokens, output_tokens=llm.output_tokens,
                             safety_tokens=llm.safety_tokens) if llm.context_tokens else None),
            }
        if route == "/health":
            if method != "GET":
                raise ApiRequestError(
                    "method not allowed",
                    status=HTTPStatus.METHOD_NOT_ALLOWED,
                )
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "EquipmentRAG",
                "api_version": "v1",
                "release_version": __version__,
                "read_auth": bool(self._config.read_access),
                **({} if self._config.read_access else {"equipment": self._config.equipment.name}),
            }
        if route not in {"/v1/retrieve", "/v1/answer", "/v1/scope", "/v1/cancel", "/v1/ready",
                         "/v1/context", "/v1/evidence", "/v1/verify-evidence"}:
            raise ApiRequestError("endpoint not found", status=HTTPStatus.NOT_FOUND)
        if method != "POST":
            raise ApiRequestError(
                "method not allowed",
                status=HTTPStatus.METHOD_NOT_ALLOWED,
            )
        if not isinstance(payload, Mapping):
            raise ApiRequestError("request body must be a JSON object")

        source_type = _source_type(payload.get("source_type", "all"))
        top_k = _optional_top_k(payload.get("top_k"))
        include_content = _boolean(payload.get("include_content", False), "include_content")
        try:
            grant = self._readers.identify(authorization)
        except AccessDenied as exc:
            raise ApiRequestError("Reader authentication required", status=401) from exc
        scope = None
        if grant:
            scope = {
                "equipment": grant.equipment, "project": grant.project,
                "repository": grant.repository, "software_build": grant.software_build,
                "generation": grant.generation,
                **({"source_commit": grant.source_commit} if grant.source_commit else {}),
            }
        if route == "/v1/scope":
            if not scope:
                raise ApiRequestError("No approved reader scope", status=403)
            _reject_unknown_keys(payload, set())
            return HTTPStatus.OK, {"scope": scope}
        owner = grant.token_env if grant else None
        if route == "/v1/evidence":
            _reject_unknown_keys(payload, {"evidence_id"})
            evidence_id = _required_string(payload.get("evidence_id"), "evidence_id")
            key, _, label = evidence_id.partition(".")
            with self._work.admit(owner, request_id, False) as ticket, ticket.acquire(self._request_lock.lock):
                entry = self._checked_snapshot(owner, key, label)
                source = entry.sources[label]
                return 200, {"status": "SUCCESS", "retrieval_id": key, "scope": scope,
                             "source": evidence_item(source, source.code, key)}
        if route == "/v1/verify-evidence":
            _reject_unknown_keys(payload, {"retrieval_id", "answer"})
            key = _required_string(payload.get("retrieval_id"), "retrieval_id")
            answer = _required_string(payload.get("answer"), "answer")
            with self._work.admit(owner, request_id, False) as ticket:
                with ticket.acquire(self._request_lock.lock):
                    entry = self._checked_snapshot(owner, key)
                # CPU-only checks need no publication lock. Recheck before release
                # in case the entry expired or a new index was published meanwhile.
                result = verify_answer(key, entry, answer)
                with ticket.acquire(self._request_lock.lock):
                    self._checked_snapshot(owner, key)
                    return 200, {**result, "retrieval_id": key, "scope": scope}
        if route == "/v1/cancel":
            _reject_unknown_keys(payload, {"request_id"})
            self._work.cancel(owner, payload.get("request_id"))
            return HTTPStatus.ACCEPTED, {"status": "cancelling"}
        probe = route == "/v1/ready"
        if probe:
            _reject_unknown_keys(payload, {"source_type", "query", "filters", "check_answer"})
            check_answer = _boolean(payload.get("check_answer", False), "check_answer")
            query = _required_string(payload.get("query"), "query")
            route = "/v1/answer" if check_answer else "/v1/retrieve"
            payload = {"question" if check_answer else "query": query, "filters": payload.get("filters")}
            top_k = 5
        requested = payload.get("filters")
        if grant:
            if "conversation" in payload or "retrieval_query" in payload:
                raise ApiRequestError("Scoped API accepts single-turn evidence only", status=403)
            try:
                requested = constrain(grant, source_type, requested, route == "/v1/answer")
            except AccessDenied as exc:
                raise ApiRequestError("Outside approved read scope", status=403) from exc
        filters = build_json_filters(requested, source_type, self._config)

        answering = route == "/v1/answer"
        with self._work.admit(owner, request_id, answering) as ticket:
            if route == "/v1/context":
                if "used_tokens" in payload and grant and not grant.allow_answer:
                    raise ApiRequestError("Tokenizer access requires answer permission", status=403)
                return 200, self._agent_context(payload, source_type, filters, top_k, owner, scope, ticket)
            try:
                data, sources = self._execute(
                    payload, source_type, filters, top_k, include_content, answering, ticket, probe, scope
                )
            except (RagError, ApiRequestError) as exc:
                if not probe or (isinstance(exc, ApiRequestError) and exc.status != 503):
                    raise
                return self._readiness("retrieval_failed", answering)
            if grant and any(not in_scope(s, filters, source_type) for s in sources):
                raise ApiRequestError("Outside approved read scope", status=403)
            if probe:
                expected = {"code", "document"} if source_type == "all" else {source_type}
                relevant = supporting_hits(expand_aliases(query, self._config.search.term_aliases), sources)
                if not expected <= {s.source_type for s in relevant}:
                    return self._readiness("missing_evidence", answering)
                if answering and data.get("finish_reason") not in ("stop", "eos"):
                    return self._readiness("answer_held", answering)
                return self._readiness("ready", answering)
            if grant:
                data["scope"] = scope
                for item in data["sources"]:
                    item.pop("file_path", None)
            return HTTPStatus.OK, data

    def _checked_snapshot(self, owner, key, label=None):
        entry = self._evidence.lookup(owner, self._request_lock.epoch, key, label)
        self._check_index_consistency(entry.kind, entry.filters)
        if self._config.generation_id:
            self._probe_storage()
        if owner is not None and any(not in_scope(s, entry.filters, entry.kind) for s in entry.sources.values()):
            raise ApiRequestError("Outside approved read scope", status=403)
        return entry

    # The offline evaluator observes the same authorized candidates and excerpts.
    _select_context = staticmethod(select_context)

    def _agent_context(self, payload, kind, filters, top_k, owner, scope, ticket):
        keys = {"max_sources", "max_tokens", "max_chars", "compression"}
        _reject_unknown_keys(payload, keys | {"query", "source_type", "filters", "top_k", "history", "used_tokens"})
        history = _boolean(payload.get("history", False), "history")
        if history:
            if scope:
                raise ApiRequestError("History is unavailable to scoped readers", status=403)
            if kind != "document" or not filters.document_id or not filters.revision:
                raise ApiRequestError("History requires document source_type, document_id and revision")
        budget = Budget(**{k: payload[k] for k in keys if k in payload})
        query = _required_string(payload.get("query"), "query")
        if len(query) > 4096:
            raise ApiRequestError("Agent query exceeds 4096 characters")
        used = payload.get("used_tokens")
        llm = self._config.llm
        if "used_tokens" in payload and (type(used) is not int or used < 0 or not llm.context_tokens):
            raise ApiRequestError("used_tokens requires a nonnegative integer and managed llama.cpp")
        with ticket.acquire(self._request_lock.lock):
            epoch = self._request_lock.epoch
            self._check_index_consistency(kind, filters)
            if self._config.generation_id:
                self._probe_storage()
            service = self._service(kind)
            issue = None
            if isinstance(service, RagService):
                sources, issue = service.retrieve_with_status(query, top_k=top_k, filters=filters)
            else:
                sources = service.retrieve(query, top_k=top_k, filters=filters)
            ticket.check()
            if scope and any(not in_scope(s, filters, kind) for s in sources):
                raise ApiRequestError("Outside approved read scope", status=403)
            if history and any(s.source_type != "document" or s.document_id != filters.document_id
                               or s.revision != filters.revision for s in sources):
                raise ApiRequestError("Historical edition mismatch", status=409)
        # Tokenization can block. Keep index writers free, then revalidate
        # the publication epoch before exposing or caching evidence.
        counter = None
        try:
            if used is not None:
                client = create_llm_client(llm)
                capacity = client.context_limit()
                available = capacity - used - llm.output_tokens - llm.safety_tokens
                if available <= 0:
                    raise ApiRequestError("No evidence budget remains", status=413)
                budget = replace(budget, max_tokens=min(budget.max_tokens, available))

                def counter(text):
                    ticket.check()
                    return client.count_tokens(text)

            result, originals = self._select_context(
                expand_aliases(query, self._config.search.term_aliases), sources, budget,
                issue=issue, history=history, token_counter=counter,
            )
        except LlmError as exc:
            raise ApiRequestError("llama.cpp token counter unavailable", status=503) from exc
        if used is not None:
            result["stats"].update(context_limit=capacity, used_tokens=used, evidence_limit=budget.max_tokens,
                                   output_tokens=llm.output_tokens, safety_tokens=llm.safety_tokens)
        result["scope"] = scope
        binding = scope or {}
        build, commit = binding.get("software_build", ""), binding.get("source_commit", "")
        result["policy"] = _search_policy(query, originals.values(), binding)
        with ticket.acquire(self._request_lock.lock):
            if epoch != self._request_lock.epoch:
                raise ApiRequestError("Index changed during selection. Retry.", status=503)
            if originals:
                if history:
                    result["status"] = "HISTORICAL_REFERENCE"
                self._evidence.save(result["retrieval_id"], owner, self._request_lock.epoch, kind, filters, query,
                                    originals, build=build, commit=commit, history=history)
        return result

    @staticmethod
    def _readiness(reason, answering):
        ready = reason == "ready"
        return (200 if ready else 503), {
            "status": "ready" if ready else "not_ready", "reason": reason,
            "check": "answer" if answering else "retrieve", "release_version": __version__,
        }

    def _probe_storage(self):
        config = self._config
        if not (config.chromadb.path / "chroma.sqlite3").is_file() or (
            config.search.mode == "hybrid" and config.search.lexical_backend == "sqlite_fts5"
            and not config.search.lexical_path.is_file()
        ):
            raise ApiRequestError("Missing index storage", status=503)
        if config.generation_id:
            try:
                pointer = json.loads((config.generation_root / "active.json").read_text(encoding="utf-8"))
                if not isinstance(pointer, dict) or pointer.get("current") != config.generation_id:
                    raise ValueError
            except (OSError, ValueError) as exc:
                raise ApiRequestError("Generation changed", status=503) from exc

    def _execute(self, payload, source_type, filters, top_k, include_content, answering, ticket, probe, scope):
        publication = self._request_lock
        epoch = None

        @contextmanager
        def read_window():
            nonlocal epoch
            with ticket.acquire(publication.lock):
                self._check_index_consistency(source_type, filters)
                if probe:
                    self._probe_storage()
                epoch = publication.epoch
                yield

        if not answering:
            _reject_unknown_keys(
                payload,
                {"query", "source_type", "top_k", "filters", "include_content"},
            )
            query = _required_string(payload.get("query"), "query")
            with read_window():
                service = self._service(source_type)
                sources = service.retrieve(query, top_k=top_k, filters=filters)
            return {
                "query": query,
                "source_type": source_type,
                "result_count": len(sources),
                "policy": _search_policy(query, sources, scope or {}),
                "sources": [
                    source.to_dict(include_code=include_content)
                    for source in sources
                ],
            }, sources

        _reject_unknown_keys(
            payload,
            {
                "question",
                "source_type",
                "top_k",
                "filters",
                "include_content",
                "temperature",
                "max_tokens",
                "conversation",
                "retrieval_query",
            },
        )
        question = _required_string(payload.get("question"), "question")
        conversation = _conversation(payload.get("conversation"))
        retrieval_query = _optional_string(
            payload.get("retrieval_query"),
            "retrieval_query",
        )
        temperature = _number(payload.get("temperature", 0.1), "temperature")
        if not 0 <= temperature <= 2:
            raise ApiRequestError("temperature must be between 0 and 2")
        max_tokens = _optional_positive_int(payload.get("max_tokens"), "max_tokens")
        options = dict(top_k=top_k, filters=filters, temperature=temperature,
                       max_tokens=max_tokens, conversation=conversation, retrieval_query=retrieval_query)
        with ticket.acquire(self._work.generation):
            service = self._service(source_type)
            if isinstance(service, RagService):
                answer = service.ask(question, _read_window=read_window(), _checkpoint=ticket.check,
                                     _deployment=scope, **options)
            else:
                # Compatibility with external single-step service implementations.
                with read_window():
                    answer = service.ask(question, **options)
            ticket.check()
            if self.ingestion is not None and source_type != "code":
                with ticket.acquire(publication.lock):
                    self._check_index_consistency(source_type, filters)
                    if publication.epoch != epoch:
                        raise ApiRequestError("Index changed during generation. Retry.", status=503)
        result = answer.to_dict(include_source_code=include_content)
        self.last_usage = result.get("usage")
        return result, answer.sources

    def _service(self, source_type: str) -> RetrievalService:
        with self._service_lock:
            service = self._services.get(source_type)
            if service is None:
                service = self._service_factory(self._config, source_type)
                self._services[source_type] = service
            return service


class EquipmentRagHttpServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 32

    def process_request(self, request, client_address):
        # Bound handler threads even for clients that never finish the HTTP body.
        request.settimeout(15)
        if not self._connections.acquire(blocking=False):
            try:
                request.sendall(b"HTTP/1.0 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n")
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._connections.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._connections.release()

    def __init__(self, address: tuple[str, int], application: ApiApplication, *, console=None) -> None:
        if console is not None and (address[0] != "127.0.0.1" or application._config.read_access
                                    or not application.ingestion or application._config.generation_root):
            raise ValueError("Management requires a dedicated local launcher")
        self.console = console
        self._connections = threading.BoundedSemaphore(32)
        self.application = application
        super().__init__(address, EquipmentRagRequestHandler)


class EquipmentRagRequestHandler(BaseHTTPRequestHandler):
    server: EquipmentRagHttpServer

    def do_GET(self) -> None:
        self._handle()

    def do_POST(self) -> None:
        self._handle()

    def do_PUT(self) -> None:
        self._handle()

    def do_DELETE(self) -> None:
        self._handle()

    def log_message(self, format: str, *args: object) -> None:
        return

    def _handle(self) -> None:
        try:
            if self.path.startswith("/v1/manage/") and self.server.console is not None:
                host = "127.0.0.1:" + str(self.server.server_port)
                if (self.command != "POST" or self.client_address[0] != "127.0.0.1"
                        or self.headers.get_all("Host") != [host]
                        or self.headers.get_all("Origin") != ["http://" + host]):
                    raise ApiRequestError("로컬 관리 화면에서 실행하세요.", status=403)
                action = self.path[len("/v1/manage/"):]
                console = self.server.console
                console.authorize(action, self.headers.get("Authorization", ""))
                result = console.request(action, self._read_payload())
                self._write_json(200, result)
                return
            self.server.application.authorize_ingestion(self.path, self.headers.get('Authorization', ''))
            if self.command == "GET":
                asset = load_static_asset(self.path)
                if asset is not None:
                    content_type, body = asset
                    self._write_static(HTTPStatus.OK, content_type, body)
                    return
            payload = self._read_payload() if self.command == "POST" else None
            # Keep adapters implementing the original dispatch signature working.
            options = {}
            if "X-Request-ID" in self.headers:
                options["request_id"] = self.headers["X-Request-ID"]
            status, response = self.server.application.dispatch(
                self.command,
                self.path,
                payload,
                authorization=self.headers.get('Authorization', ''),
                **options,
            )
        except ApiRequestError as exc:
            status, response = exc.status, {"error": str(exc)}
        except RagError as exc:
            status, response = HTTPStatus.UNPROCESSABLE_ENTITY, {
                "error": "Retrieval failed" if self.server.application._config.read_access else str(exc)
            }
        except Exception:
            status, response = HTTPStatus.INTERNAL_SERVER_ERROR, {
                "error": "internal server error"
            }
        try:
            self._write_json(int(status), response)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def _read_payload(self) -> Mapping[str, Any]:
        content_type = self.headers.get_content_type()
        if content_type != "application/json":
            raise ApiRequestError(
                "Content-Type must be application/json",
                status=HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
            )
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise ApiRequestError("Content-Length is required")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise ApiRequestError("Content-Length is invalid") from exc
        if length <= 0:
            raise ApiRequestError("request body is empty")
        upload = self.server.console is not None and self.path == "/v1/manage/upload"
        limit = MAX_BODY_BYTES if upload or urlsplit(self.path).path.startswith('/v1/ingestion/') else _MAX_REQUEST_BYTES
        if length > limit:
            raise ApiRequestError(
                "request body is too large",
                status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ApiRequestError("request body is not valid UTF-8 JSON") from exc
        if not isinstance(payload, Mapping):
            raise ApiRequestError("request body must be a JSON object")
        return payload

    def _write_json(self, status: int, payload: Mapping[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        if status == 429:
            self.send_header("Retry-After", "1")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", _CONTENT_SECURITY_POLICY)
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def _write_static(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(int(status))
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", _CONTENT_SECURITY_POLICY)
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)


def load_static_asset(path: str) -> tuple[str, bytes] | None:
    route = urlsplit(path).path
    definition = _STATIC_ROUTES.get(route)
    if definition is None:
        return None
    file_name, content_type = definition
    try:
        body = (_WEB_ROOT / file_name).read_bytes()
    except OSError as exc:
        raise RuntimeError("EquipmentRAG UI asset is unavailable") from exc
    return content_type, body


def build_json_filters(
    value: object,
    source_type: str,
    config: AppConfig,
) -> CodeSearchFilters | DocumentSearchFilters | UnifiedSearchFilters:
    if value is None:
        data: Mapping[str, Any] = {}
    elif isinstance(value, Mapping):
        data = value
    else:
        raise ApiRequestError("filters must be a JSON object")
    _reject_unknown_keys(data, {"code", "document"}, prefix="filters")
    code_data = _mapping(data.get("code"), "filters.code")
    document_data = _mapping(data.get("document"), "filters.document")

    code = None
    if source_type in {"code", "all"}:
        _reject_unknown_keys(
            code_data,
            {"equipment", "repository", "relative_path", "class_name", "method_name"},
            prefix="filters.code",
        )
        code = CodeSearchFilters(
            equipment=_optional_string(code_data.get("equipment"), "filters.code.equipment")
            or config.equipment.name,
            repository=_optional_string(code_data.get("repository"), "filters.code.repository"),
            relative_path=_optional_string(code_data.get("relative_path"), "filters.code.relative_path"),
            class_name=_optional_string(code_data.get("class_name"), "filters.code.class_name"),
            method_name=_optional_string(code_data.get("method_name"), "filters.code.method_name"),
        )

    document = None
    if source_type in {"document", "all"}:
        _reject_unknown_keys(
            document_data,
            {
                "project",
                "equipment",
                "unit",
                "document_type",
                "revision",
                "document_status",
                "is_latest",
                "document_id",
                "file_extension",
                "domain",
                "model_number",
                "manufacturer",
            },
            prefix="filters.document",
        )
        revision = _optional_string(
            document_data.get("revision"),
            "filters.document.revision",
        )
        status = (
            _optional_string(
                document_data.get("document_status"),
                "filters.document.document_status",
            )
            if "document_status" in document_data
            else (None if revision else "active")
        )
        latest = (
            _optional_boolean(
                document_data.get("is_latest"),
                "filters.document.is_latest",
            )
            if "is_latest" in document_data
            else (None if revision else True)
        )
        domain = _optional_string(document_data.get("domain"), "filters.document.domain")
        if domain is not None and domain not in DOMAINS:
            raise ApiRequestError("filters.document.domain must be work, equipment or reference")
        document = DocumentSearchFilters(
            domain=domain,
            model_number=_optional_string(document_data.get("model_number"), "filters.document.model_number"),
            manufacturer=_optional_string(document_data.get("manufacturer"), "filters.document.manufacturer"),
            project=_optional_string(document_data.get("project"), "filters.document.project"),
            equipment=_optional_string(document_data.get("equipment"), "filters.document.equipment")
            or config.equipment.name,
            unit=_optional_string(document_data.get("unit"), "filters.document.unit"),
            document_type=_optional_string(document_data.get("document_type"), "filters.document.document_type"),
            revision=revision,
            document_status=status,
            is_latest=latest,
            document_id=_optional_string(document_data.get("document_id"), "filters.document.document_id"),
            file_extension=_optional_string(document_data.get("file_extension"), "filters.document.file_extension"),
        )

    if source_type == "all":
        return UnifiedSearchFilters(code=code, document=document)
    if source_type == "document":
        assert document is not None
        return document
    assert code is not None
    return code


def _search_policy(query, sources, binding):
    warnings = policy_warnings(query, sources, binding.get("software_build", ""), binding.get("source_commit", ""))
    return {"preferred_domains": list(preferences(query)), "warnings": warnings}


def _mapping(value: object, name: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ApiRequestError(f"{name} must be a JSON object")
    return value


def _reject_unknown_keys(
    value: Mapping[str, Any],
    allowed: set[str],
    *,
    prefix: str = "request",
) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ApiRequestError(f"unknown {prefix} field(s): {', '.join(unknown)}")


def _source_type(value: object) -> str:
    if not isinstance(value, str) or value not in _SOURCE_TYPES:
        raise ApiRequestError("source_type must be 'code', 'document', or 'all'")
    return value


def _required_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ApiRequestError(f"{name} must be a non-empty string")
    return value.strip()


def _optional_string(value: object, name: str) -> str | None:
    if value is None:
        return None
    return _required_string(value, name)


def _conversation(value: object) -> tuple[ChatMessage, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ApiRequestError("conversation must be a JSON array")
    if len(value) > _MAX_CONVERSATION_MESSAGES:
        raise ApiRequestError(
            f"conversation must not exceed {_MAX_CONVERSATION_MESSAGES} messages"
        )
    messages: list[ChatMessage] = []
    expected_role = "user"
    for index, item in enumerate(value):
        name = f"conversation[{index}]"
        if not isinstance(item, Mapping):
            raise ApiRequestError(f"{name} must be a JSON object")
        _reject_unknown_keys(item, {"role", "content"}, prefix=name)
        role = _required_string(item.get("role"), f"{name}.role")
        if role not in {"user", "assistant"}:
            raise ApiRequestError(f"{name}.role must be 'user' or 'assistant'")
        if role != expected_role:
            raise ApiRequestError(
                "conversation messages must alternate user and assistant"
            )
        content = _required_string(item.get("content"), f"{name}.content")
        messages.append(ChatMessage(role, content))
        expected_role = "assistant" if role == "user" else "user"
    if messages and messages[-1].role != "assistant":
        raise ApiRequestError("conversation must end with an assistant message")
    return tuple(messages)


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ApiRequestError(f"{name} must be a boolean")
    return value


def _optional_boolean(value: object, name: str) -> bool | None:
    if value is None:
        return None
    return _boolean(value, name)


def _optional_positive_int(value: object, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ApiRequestError(f"{name} must be a positive integer or null")
    return value


def _optional_top_k(value: object) -> int | None:
    result = _optional_positive_int(value, "top_k")
    if result is not None and result > 100:
        raise ApiRequestError("top_k must not exceed 100")
    return result


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ApiRequestError(f"{name} must be a number")
    return float(value)


def validate_bind_address(host: str, *, allow_remote: bool) -> None:
    if allow_remote or host.casefold() == "localhost":
        return
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback:
        raise ApiRequestError(
            "non-loopback binding requires --allow-remote"
        )


def serve(
    config: AppConfig,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    allow_remote: bool = False,
    ingestion_root: Path | None = None,
    ingestion_key: str = "",
) -> None:
    validate_bind_address(host, allow_remote=allow_remote)
    if not config.read_access and allow_remote:
        try:
            validate_bind_address(host, allow_remote=False)
        except ApiRequestError as exc:
            raise ApiRequestError("Remote binding requires read_access") from exc
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ApiRequestError("port must be between 1 and 65535")
    application = ApiApplication(config, ingestion_root=ingestion_root, ingestion_key=ingestion_key)
    server = EquipmentRagHttpServer((host, port), application)
    try:
        if application.ingestion:
            application.ingestion.start()
        print(f"EquipmentRAG API listening on http://{host}:{port}")
        server.serve_forever()
    finally:
        server.server_close()
        if application.ingestion:
            application.ingestion.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the local EquipmentRAG JSON API")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--allow-remote", action="store_true")
    parser.add_argument('--ingestion-root', type=Path, help='Enable durable document uploads in this private directory')
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        serve(
            config,
            host=args.host,
            port=args.port,
            allow_remote=args.allow_remote,
            ingestion_root=args.ingestion_root,
            ingestion_key=os.environ.get('EQUIPMENT_RAG_INGESTION_KEY', ''),
        )
    except (ConfigError, ApiRequestError, IngestionError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
