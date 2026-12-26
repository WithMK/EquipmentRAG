"""Extractive evidence for agents. Optional tokenizer, no generation or persistent index changes."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
import re
import time
from uuid import uuid4

from app.evidence import context_issue, source_signals
from app.knowledge import part_axes, source_text
from app.operations import ApiRequestError
from app.rag_service import RagSource
from app.retrieval.terms import exact_hit, exact_terms, query_terms, signal_ids, words


@dataclass(frozen=True)
class Budget:
    max_sources: int = 8
    max_chars: int = 12000
    max_tokens: int = 4000
    compression: bool = True

    def __post_init__(self):
        for name, limit in (("max_sources", 100), ("max_chars", 200000), ("max_tokens", 65536)):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= limit:
                raise ApiRequestError(f"{name} must be an integer between 1 and {limit}")
        if not isinstance(self.compression, bool):
            raise ApiRequestError("compression must be a boolean")


# DocumentChunker has already split headings. Keep the context prefix, conditional
# paragraphs and structural blocks intact. Never summarize code or reconstruct prose.
_KEEP = re.compile(
    r"예외|주의|금지|필수|단,|경우|조건|제외|경고|미만|이상|이하|초과|하지 않|없으면|"
    r"불가|허용|해야|중단|정지|미결|보류|인터록|인터락|시에만|때만|않는|않을|(?:\d|[<>≤≥])|"
    r"\b(?:unless|except|warning|caution|must|only|not|required|prerequisite|if|never|interlock|on|off)\b|"
    r"\b[A-Za-z][A-Za-z_]*_[A-Za-z_]+|(?-i:[a-z][A-Z])|"
    r"^(?:Document:|Section:|List:|Table:|#|\s*[-*+] |\s*\d+[.)] )|\||\t",
    re.IGNORECASE | re.MULTILINE,
)


def excerpt(source, terms, identifiers):
    text = source.code
    if (source.source_type != "document" or not source.file_name.lower().endswith((".md", ".txt", ".docx"))
            or "```" in text or "~~~" in text or source.sheet or source.page or source.slide):
        return text
    blocks = re.split(r"\n[ \t]*\n+", text)
    if len(blocks) < 2:
        return text
    hits = [bool(terms & words(b)) or exact_hit(identifiers, b) for b in blocks]
    if not any(hit and not b.startswith(("Document:", "Section:")) for b, hit in zip(blocks, hits)):
        return text
    kept = [b for i, (b, hit) in enumerate(zip(blocks, hits)) if i == 0 or hit or _KEEP.search(b)]
    return "\n\n".join(kept) if len(kept) < len(blocks) else text


def evidence_item(source: RagSource, text: str, retrieval_id: str) -> dict:
    # Allowlist instead of forwarding provider internals or absolute document paths.
    item = {key: getattr(source, key) for key in (
        "source_id", "source_type", "record_id", "file_name", "equipment", "project",
        "domain", "model_number", "manufacturer", "author", "created_date",
        "repository", "document_type", "document_id", "revision", "document_status", "unit", "section",
        "subsection", "page", "slide", "sheet", "cell_range", "start_line", "end_line",
        "class_name", "method_name",
    ) if getattr(source, key)}
    if source.source_type == "code":
        item["relative_path"] = source.relative_path
        item["code"] = text
    else:
        item["text"] = text
        item["is_latest"] = source.is_latest
    item["evidence_id"] = f"{retrieval_id}.{source.source_id}"
    item["compressed"] = text != source.code
    return item


def _estimate(chars, ascii_chars):
    return (ascii_chars + 2) // 3 + 2 * (chars - ascii_chars)


def context_size(items):
    # Include identifiers, locators, JSON escaping and separators in the estimate.
    data = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
    ascii_count = len(data.encode("ascii", "ignore"))
    return len(data), _estimate(len(data), ascii_count)


@dataclass
class _Selection:
    accepted: list[tuple[RagSource, dict]]
    parts: list[str]
    drops: dict[str, str]
    missing: set[str]
    chars: int
    estimate: int
    measured: int


def select_context(query, sources, budget: Budget, *, issue=None, history=False, token_counter=None, drop_reasons=None):
    """Return public excerpts and exactly the corresponding original chunks."""
    requested = signal_ids(query)
    retrieval_id = uuid4().hex
    terms, ids = query_terms(query), exact_terms(query)
    selected, originals = [], {}
    before = sum(len(s.code) for s in sources)
    issue = issue or context_issue(sources, by_unit=True, history=history)
    reasons = {
        "revision_conflict": "REVISION_CONFLICT",
        "conflicting_values": "VALUE_CONFLICT",
        "insufficient_evidence": "INSUFFICIENT_EVIDENCE",
    }
    status = reasons[issue] if issue else ("SUCCESS" if sources else "NO_EVIDENCE")

    # Retain rank within each tier. Cover distinct requested signals before reserving
    # a place for a second source type. Never substitute E-0240 for E-024.
    ordered = [s for s in sources if s.code.strip() and
               (not requested or requested & source_signals(s))]
    related = []
    axis_lookup = bool(part_axes(query))
    if ids and not requested:
        # When a query names a symbol keep references to it, including callers.
        # A similarly named method is not a substitute for the requested one.
        direct = []
        for source in ordered:
            body = source_text(source)
            if exact_hit(ids, body):
                direct.append(source)
            elif (terms & words(body)) or (axis_lookup and source.domain == "reference"):
                # The installed-model check has already linked this catalog
                # entry to the axis, whose tag is local to the equipment.
                related.append(source)
        ordered = direct + related if direct else []
    # The proposed order also depends on which earlier items fit. A tight model
    # budget must redo this choice rather than truncate an already selected list.
    prepared = {}

    def pick(count=None):
        enforce_tokens = count is not None or token_counter is None
        remaining = ordered.copy()
        missing = requested.copy()
        kinds, seen = set(), set()
        accepted, parts, drops = [], [], {}
        chars = ascii_chars = 2  # Both JSON brackets.
        estimated = measured = 0
        while status == "SUCCESS" and remaining and len(accepted) < budget.max_sources:
            index = next((i for i, s in enumerate(remaining)
                          if missing and missing & source_signals(s)), None)
            if index is None:
                index = next((i for i, s in enumerate(remaining) if (s.domain or s.source_type) not in kinds), 0)
            source = remaining.pop(index)
            if not accepted and source in related:
                break  # No exact hit fit in the budget.
            if id(source) not in prepared:
                text = excerpt(source, terms, ids) if budget.compression else source.code
                item = evidence_item(source, text, retrieval_id)
                # Equal excerpts may cover different original paragraphs or locators.
                key = (source.code.strip(), tuple((k, v) for k, v in item.items()
                                                 if k not in ("evidence_id", "source_id", "record_id",
                                                              "compressed", "text", "code")))
                encoded = json.dumps(item, ensure_ascii=False, separators=(",", ":"))
                prepared[id(source)] = text, item, key, encoded, len(encoded.encode("ascii", "ignore"))
            text, item, key, encoded, ascii_len = prepared[id(source)]
            if key in seen:
                continue
            comma = int(bool(parts))
            size = chars + comma + len(encoded)
            if size > budget.max_chars:
                drops[source.source_id] = "character_limit"
                continue
            ascii_size = ascii_chars + comma + ascii_len
            estimate = _estimate(size, ascii_size)
            actual = count("[" + ",".join((*parts, encoded)) + "]") if count else estimate
            if enforce_tokens and actual > budget.max_tokens:
                drops[source.source_id] = "token_limit"
                continue
            chars, ascii_chars, estimated, measured = size, ascii_size, estimate, actual
            accepted.append((source, item))
            parts.append(encoded)
            if missing:
                missing -= source_signals(source, text)
            seen.add(key)
            kinds.add(source.domain or source.source_type)
        if len(accepted) == budget.max_sources:
            for source in remaining:
                drops[source.source_id] = "source_limit"
        return _Selection(accepted, parts, drops, missing, chars, estimated, measured)

    selection = pick()
    if token_counter is not None and selection.parts:
        # Tokenize a complete proposal once when likely to fit. Counts for
        # individual JSON fragments cannot safely be added across BPE boundaries.
        if selection.estimate > budget.max_tokens:
            selection = pick(token_counter)
        else:
            proposal = "[" + ",".join(selection.parts) + "]"
            measured = token_counter(proposal)
            if measured <= budget.max_tokens:
                selection.measured = measured
            else:
                def exact(wire):
                    return measured if wire == proposal else token_counter(wire)

                selection = pick(exact)
    if drop_reasons is not None:
        drop_reasons.update(selection.drops)
    for source, item in selection.accepted:
        if not source.source_id or source.source_id in originals:
            raise ApiRequestError("Invalid source identifiers", status=503)
        selected.append(item)
        originals[source.source_id] = source

    missing_installation = axis_lookup and not any(s.domain == "equipment" for s in originals.values())
    if status == "SUCCESS" and (not selected or selection.missing or missing_installation):
        selected, originals = [], {}
        status = "INSUFFICIENT_EVIDENCE"
    data = {
        "status": status, "sources": selected, "result_count": len(selected),
        "retrieval_id": retrieval_id if selected else None,
        "stats": {
            "candidate_count": len(sources), "candidate_chars": before,
            "selected_original_chars": sum(len(s.code) for s in originals.values()),
            "returned_chars": sum(len(i.get("text", i.get("code", ""))) for i in selected),
            "context_chars": selection.chars if selected else 0,
            "estimated_tokens": selection.estimate if selected else 0,
        },
    }
    if token_counter is not None:
        data["stats"]["model_tokens"] = selection.measured if selected else 0
    return data, originals


@dataclass(frozen=True)
class Snapshot:
    expires: float
    owner: str | None
    epoch: int
    kind: str
    filters: object
    query: str
    sources: dict[str, RagSource]
    size: int
    build: str = ""
    commit: str = ""
    history: bool = False


class EvidenceCache:
    """Process-local, FIFO and time bounded. Access only under the publication lock."""

    def __init__(self, ttl=600, capacity=128, max_bytes=32 * 1024 * 1024):
        self.entries = OrderedDict()
        self.ttl, self.capacity, self.max_bytes = ttl, capacity, max_bytes
        self.size = 0

    def _evict(self):
        _, old = self.entries.popitem(last=False)
        self.size -= old.size

    def save(self, key, owner, epoch, kind, filters, query, sources, *, build="", commit="", history=False):
        size = len(query.encode("utf-8")) + sum(len(s.code.encode("utf-8")) for s in sources.values())
        if size > self.max_bytes:
            raise ApiRequestError("Evidence exceeds cache limit", status=413)
        now = time.monotonic()
        while self.entries and (len(self.entries) >= self.capacity or self.size + size > self.max_bytes
                                or next(iter(self.entries.values())).expires <= now):
            self._evict()
        self.entries[key] = Snapshot(now + self.ttl, owner, epoch, kind, filters, query, sources, size,
                                     build, commit, history)
        self.size += size

    def lookup(self, owner, epoch, key, source_id=None):
        entry = self.entries.get(key)
        if (not entry or entry.owner != owner or entry.epoch != epoch
                or entry.expires <= time.monotonic()
                or (source_id is not None and source_id not in entry.sources)):
            raise ApiRequestError("Evidence unavailable. Run the search again.", status=404)
        return entry
