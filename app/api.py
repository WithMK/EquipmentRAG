"""Loopback-first JSON API for local EquipmentRAG integrations."""

from __future__ import annotations

import argparse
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
from app.config import AppConfig, ConfigError, load_config
from app.index_guard import check_read
from app.llm.base import ChatMessage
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


class ApiRequestError(ValueError):
    """A safe client-facing API request error."""

    def __init__(self, message: str, *, status: int = HTTPStatus.BAD_REQUEST) -> None:
        super().__init__(message)
        self.status = int(status)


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
        self._request_lock = threading.Lock()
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
        if route not in {"/v1/retrieve", "/v1/answer", "/v1/scope"}:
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
            }
        if route == "/v1/scope":
            if not scope:
                raise ApiRequestError("No approved reader scope", status=403)
            _reject_unknown_keys(payload, set())
            return HTTPStatus.OK, {"scope": scope}
        requested = payload.get("filters")
        if grant:
            if "conversation" in payload or "retrieval_query" in payload:
                raise ApiRequestError("Scoped API accepts single-turn evidence only", status=403)
            try:
                requested = constrain(grant, source_type, requested, route == "/v1/answer")
            except AccessDenied as exc:
                raise ApiRequestError("Outside approved read scope", status=403) from exc
        filters = build_json_filters(requested, source_type, self._config)

        def response(data, sources):
            if grant:
                if any(not in_scope(source, filters, source_type) for source in sources):
                    raise ApiRequestError("Outside approved read scope", status=403)
                data["scope"] = scope
                for item in data["sources"]:
                    item.pop("file_path", None)
            return HTTPStatus.OK, data

        if route == "/v1/retrieve":
            _reject_unknown_keys(
                payload,
                {"query", "source_type", "top_k", "filters", "include_content"},
            )
            query = _required_string(payload.get("query"), "query")
            service = self._service(source_type)
            with self._request_lock:
                self._check_index_consistency(source_type, filters)
                sources = service.retrieve(query, top_k=top_k, filters=filters)
            return response({
                "query": query,
                "source_type": source_type,
                "result_count": len(sources),
                "sources": [
                    source.to_dict(include_code=include_content)
                    for source in sources
                ],
            }, sources)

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
        service = self._service(source_type)
        with self._request_lock:
            self._check_index_consistency(source_type, filters)
            answer = service.ask(
                question,
                top_k=top_k,
                filters=filters,
                temperature=temperature,
                max_tokens=max_tokens,
                conversation=conversation,
                retrieval_query=retrieval_query,
            )
        return response(answer.to_dict(include_source_code=include_content), answer.sources)

    def _service(self, source_type: str) -> RetrievalService:
        with self._service_lock:
            service = self._services.get(source_type)
            if service is None:
                service = self._service_factory(self._config, source_type)
                self._services[source_type] = service
            return service


class EquipmentRagHttpServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], application: ApiApplication) -> None:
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
            self.server.application.authorize_ingestion(self.path, self.headers.get('Authorization', ''))
            if self.command == "GET":
                asset = load_static_asset(self.path)
                if asset is not None:
                    content_type, body = asset
                    self._write_static(HTTPStatus.OK, content_type, body)
                    return
            payload = self._read_payload() if self.command == "POST" else None
            status, response = self.server.application.dispatch(
                self.command,
                self.path,
                payload,
                authorization=self.headers.get('Authorization', ''),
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
        self._write_json(int(status), response)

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
        limit = MAX_BODY_BYTES if urlsplit(self.path).path.startswith('/v1/ingestion/') else _MAX_REQUEST_BYTES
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
        document = DocumentSearchFilters(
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
