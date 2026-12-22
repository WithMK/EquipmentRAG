"""HTTP read principals are independent from managed upload credentials."""

import hmac
import os
from collections.abc import Mapping

from app.config import AppConfig, ConfigError, ReadGrant


class AccessDenied(ValueError):
    pass


class Readers:
    def __init__(self, config: AppConfig, upload_key: str):
        self._tokens = {}
        for grant in config.read_access:
            value = os.environ.get(grant.token_env, "")
            if (not value.isascii() or not value.isprintable() or " " in value
                    or len(value) < 24 or value == upload_key or value in self._tokens):
                raise ConfigError("Missing, invalid or reused reader credential")
            if (not config.generation_id or grant.generation != config.generation_id
                    or (grant.repository and "code" not in config.generation_sources)
                    or (grant.project and "document" not in config.generation_sources)):
                raise ConfigError("Reader approval does not match the published generation")
            self._tokens[value] = grant

    def identify(self, authorization: str) -> ReadGrant | None:
        if not self._tokens:
            return None
        selected = None
        for value, grant in self._tokens.items():
            if hmac.compare_digest(authorization.encode(), ("Bearer " + value).encode()):
                selected = grant
        if not selected:
            raise AccessDenied("Reader authentication required")
        return selected


def constrain(grant: ReadGrant, kind: str, supplied: object, answering: bool) -> dict:
    """Reject explicit scope changes (including nulls) before any provider is opened."""
    requested = {} if supplied is None else supplied
    kinds = ("code", "document") if kind == "all" else (kind,)
    if (answering and not grant.allow_answer) or not isinstance(requested, Mapping):
        raise AccessDenied
    if set(requested) - set(kinds):
        raise AccessDenied
    result = {}
    for target in kinds:
        values = requested.get(target, {})
        if not isinstance(values, Mapping):
            raise AccessDenied
        fixed = {"equipment": grant.equipment}
        if target == "document":
            if not grant.project:
                raise AccessDenied
            fixed.update(project=grant.project, document_status="active", is_latest=True)
        else:
            if not grant.repository:
                raise AccessDenied
            fixed.update(repository=grant.repository)
        for key, value in fixed.items():
            if key in values and (type(values[key]) is not type(value) or values[key] != value):
                raise AccessDenied
        result[target] = {**values, **fixed}
    return result


def in_scope(source, filters, kind: str) -> bool:
    """Check actual evidence, including lexical hits, before generation or disclosure."""
    if source.source_type not in {"code", "document"} or kind not in ("all", source.source_type):
        return False
    scope = getattr(filters, source.source_type, None) if kind == "all" else filters
    if not scope or not scope.equipment or source.equipment != scope.equipment:
        return False
    if source.source_type == "code":
        return bool(scope.repository and source.repository == scope.repository)
    return bool(
        scope.project and source.project == scope.project
        and source.document_id and source.revision.strip()
        and source.document_status == "active" and source.is_latest is True
        and (not scope.revision or scope.revision == source.revision)
        and (not scope.document_id or scope.document_id == source.document_id)
        and (not scope.unit or scope.unit == source.unit)
        and (not scope.domain or scope.domain == source.domain)
        and (not scope.model_number or scope.model_number == source.model_number)
        and (not scope.manufacturer or scope.manufacturer == source.manufacturer)
    )
