"""Deterministic release checks. A valid citation alone does not establish truth."""

import re

from app.knowledge import part_axes, policy_warnings, requested_models
from app.retrieval.terms import ALARM, alarms, axes, query_terms, words

HOLDS = {
    "deployment_unconfirmed": "배포 빌드와 코드의 대응 관계를 확인할 수 없습니다. 색인한 소스를 참고하세요.",
    "commit_unconfirmed": "요청한 커밋과 배포 빌드의 대응 관계를 확인할 수 없습니다.",
    "installed_model_unconfirmed": "현행 설비 자료에서 장착 형번을 하나로 확인할 수 없습니다.",
    "matching_reference_missing": "장착 형번과 일치하는 부품 자료가 필요합니다.",
    "insufficient_evidence": "질문과 일치하는 근거가 부족해 답변을 보류했습니다.",
    "conflicting_values": "근거에 같은 항목의 기준값이 다르게 기록되어 답변을 보류했습니다.",
    "revision_conflict": "현행 개정이나 적용 범위를 하나로 확인할 수 없습니다.",
    "missing_citation": "근거 인용이 없어 답변을 보류했습니다.",
    "invalid_citation": "현재 검색 결과에 없는 인용이 포함되어 답변을 보류했습니다.",
    "unsupported_claim": "알람 코드, 수치 또는 조건이 인용한 원문과 일치하지 않습니다.",
    "length": "생성이 길이 제한으로 중단됐습니다. 원문을 확인하세요.",
    "incomplete": "생성이 정상적으로 끝나지 않았습니다. 원문을 확인하세요.",
    "llm_unavailable": "답변 모델을 사용할 수 없습니다. 검색된 원문을 확인하세요.",
}

_CITATION = re.compile(r"\[([SCD][1-9][0-9]*)\]")
_SUSPECT = re.compile(r"\[\s*(?:[A-Za-z]\s*\d|[SCD](?:\s|\]|$)|\d+\])", re.I)
_VALUE = re.compile(
    r"(?:(?P<before>>=|<=|==|!=|>|<|≥|≤)\s*|(?<![A-Za-z0-9_.]))"
    r"(?P<number>[+-]?\d+(?:\.\d+)?)\s{0,4}"
    r"(?P<unit>milliseconds?|msec|ms|µs|us|sec|rpm|mm|cm|kPa|MPa|bar|Hz|°C|℃|%|[A-Za-zµ°]+|초|분|시간|회|도)?"
    r"\s{0,4}(?P<after>초과|미만|이상|이하)?(?![A-Za-z0-9_])"
)
COMPARISONS = {"초과": ">", "이상": ">=", "미만": "<", "이하": "<=", "≥": ">=", "≤": "<="}


def alarm_hits(question, sources):
    requested = alarms(question)
    if not requested:
        return sources
    relevant = tuple(s for s in sources if requested & alarms(s.code + " " + s.model_number))
    if requested - set().union(*(alarms(s.code + " " + s.model_number) for s in relevant)):
        return ()
    return relevant


def supporting_hits(question, sources):
    """For protected free text require a shared term, allowing Korean particles."""
    if alarms(question):
        return alarm_hits(question, sources)
    terms = query_terms(question)
    return tuple(s for s in sources if terms & words(" ".join(
        (s.code, s.file_name, s.class_name, s.method_name, s.section, s.unit, s.model_number, s.manufacturer, s.author)
    )))


def _values(text):
    for match in _VALUE.finditer(ALARM.sub("", text)):
        op = match["before"] or match["after"]
        yield match["number"], match["unit"], COMPARISONS.get(op, op)


def value_issue(value, supported):
    """Keep the number, unit and comparison bound together, without conversion."""
    number, unit, _ = value
    if value in supported:
        return None
    if not any(n == number for n, _, _ in supported):
        return "VALUE_MISMATCH"
    if not any(n == number and u == unit for n, u, _ in supported):
        return "UNIT_MISMATCH"
    return "CONDITION_MISMATCH"


_PARAMETER = re.compile(
    r"(?P<key>[A-Za-z][A-Za-z0-9_]{1,50}|[가-힣]{2,30})[ \t]*(?:[:=]|은|는)[ \t]*"
    r"(?P<value>[+-]?[0-9]+(?:\.[0-9]+)?[ \t]*(?:ms|mm|sec|bar|kPa|MPa|Hz|℃|초|분|회|%)(?:[ \t]*(?:이상|이하|초과|미만))?)"
)


def context_issue(sources, *, by_unit=False, history=False):
    editions = {}
    parameters = {}
    if len({s.equipment for s in sources if s.equipment}) > 1:
        return "revision_conflict"
    for source in sources:
        for match in _PARAMETER.finditer(source.code):
            field = match["key"].casefold()
            value = "".join(match["value"].split())
            # An unspecified unit can overlap every unit. Never use an empty
            # tag to disambiguate otherwise conflicting limits.
            unit = source.unit.strip().casefold() if by_unit else ""
            limits = parameters.setdefault(field, {})
            if limits.setdefault(unit, value) != value:
                return "conflicting_values"
            if "" in limits and (limits[""] != value or (not unit and len(set(limits.values())) > 1)):
                return "conflicting_values"
        if source.source_type != "document":
            continue
        if not history and (source.is_latest is not True or source.document_status != "active"):
            return "revision_conflict"
        key = (source.equipment, source.document_id)
        value = (source.project, source.revision, source.relative_path)
        if editions.setdefault(key, value) != value:
            return "revision_conflict"
    return None


def answer_issue(content, finish, sources, *, strict=False, question="", build="", commit=""):
    if finish == "length":
        return "length"
    if finish not in ("stop", "eos") or not content.strip():
        return "incomplete"
    by_id = {s.source_id: s.code + " " + s.model_number for s in sources}
    if (len(by_id) != len(sources) or _SUSPECT.search(_CITATION.sub("", content))
            or re.search(r"\[\s*[SCD][^]\n]*[0-9]", _CITATION.sub("", content))):
        return "invalid_citation"
    ids = _CITATION.findall(content)
    if not ids:
        return "missing_citation"
    if any(key not in by_id for key in ids):
        return "invalid_citation"
    cited = [s for s in sources if s.source_id in ids]
    for text in (question, content):
        warnings = policy_warnings(text, cited, build, commit)
        if warnings:
            return warnings[0].lower()
    if alarms(question) - set().union(*(alarms(by_id[key]) for key in ids)):
        return "unsupported_claim"
    if not _CITATION.sub("", content).strip():
        return "missing_citation"
    for line in content.splitlines():
        claim = _CITATION.sub("", line).strip()
        if not claim:
            continue
        refs = _CITATION.findall(line)
        if strict and not refs:
            return "missing_citation"
        evidence = [by_id[key] for key in refs]
        if part_axes(question):
            if axes(claim) - axes(question):
                return "unsupported_claim"
            bound = {s.model_number.upper() for s in cited if s.source_id in refs and s.model_number}
            if requested_models(claim) - bound:
                return "unsupported_claim"
        if alarms(claim) - set().union(*(alarms(text) for text in evidence)):
            return "unsupported_claim"
        # Compare the unit and boundary together, without converting values.
        values = {entry for text in evidence for entry in _values(text)}
        for number, unit, op in _values(claim):
            if not (unit or op or strict):
                continue
            if value_issue((number, unit, op), values):
                return "unsupported_claim"
    return None
