"""Conservative, offline checks for a draft citing one server-owned search."""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

from app.agent_context import Snapshot
from app.evidence import COMPARISONS, context_issue, io_claim_supported, value_issue
from app.knowledge import policy_warnings
from app.operations import ApiRequestError
from app.retrieval.terms import ALARM, alarms, exact_hit, exact_terms, normalize_tags

_CITE = re.compile(r"\[(?:([0-9a-f]{32})\.)?([SCD][1-9][0-9]*)\]")
_REV = re.compile(r"(?<![A-Za-z0-9_])(?:(?:revision|rev\.?|개정|버전)[ \t]{0,8}[:=]?[ \t]{0,8}"
                  r"([a-z]*\d+(?:[.\-]\d+)*)|([rv]\d+(?:\.\d+)*))(?![A-Za-z0-9_])", re.I)
_TOKEN = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]*(?:[.\-][A-Za-z0-9_]+)*")
_SYMBOL = re.compile(r"[a-z][A-Z]|[0-9_]")
_MEASURE = re.compile(
    r"(?:(?P<before>>=|<=|==|!=|>|<|≥|≤|최대|최소)[ \t]*|(?<![A-Za-z0-9_.]))"
    r"(?P<number>[±+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)[ \t]*"
    r"(?P<unit>[A-Za-zμ°]+(?:/[A-Za-zμ°]+)?[23]?|%|밀리초|초|분|시간|회|도|개|장|번|대|점)?"
    r"[ \t]*(?P<after>초과|미만|이상|이하|이내)?"
)
_BOUNDS = {**COMPARISONS, "최대": "<=", "최소": ">=", "이내": "<="}
_ENDING = re.compile(r"(?:입니다|합니다|한다|이다|으로|에서|은|는|이|가|의|을|를|에|와|과|로)$")
_FILLER = {"", "기준", "값", "및", "시", "알람", "코드", "문서", "함수", "메서드", "번호"}
_SPLIT = re.compile(r"[\n;]|(?<=[.!?。])\s+")
_ROW = re.compile(_SPLIT.pattern + r"|[,，](?!\d)")
_STATES = {"on", "off", "true", "false", "금지", "불가", "아님", "없음", "않음"}
_HOLDS = {"UNSUPPORTED_CLAIM", "SPLIT_CLAIM", "REVISION_CONFLICT", "VALUE_CONFLICT",
          "QUESTION_MISMATCH", "AMBIGUOUS_CONDITION", "EVIDENCE_TOO_LARGE",
          "DEPLOYMENT_UNCONFIRMED", "COMMIT_UNCONFIRMED",
          "INSTALLED_MODEL_UNCONFIRMED", "MATCHING_REFERENCE_MISSING"}


@dataclass
class Facts:
    alarms: set[str]
    symbols: set[str]
    revisions: set[str]
    values: set[tuple]
    terms: set[str]


def _facts(text):
    # Normalize print variants such as ㎜ and µm. Never rescale or round units.
    text = unicodedata.normalize("NFKC", text).replace("−", "-")
    text = normalize_tags(text)
    codes = alarms(text)
    text = ALARM.sub(" ", text)
    revisions = {(m[1] or m[2]).casefold() for m in _REV.finditer(text)}
    text = _REV.sub(" ", text)
    symbols = set()

    def symbol(match):
        token = match[0]
        if match.start() and text[match.start()-1] == "/" and token in ("s2", "cm2", "mm2"):
            return token
        if _SYMBOL.search(token) or text[match.end():match.end()+1] == "(":
            symbols.add(token)
            return " "
        return token

    text = _TOKEN.sub(symbol, text)
    values = set()

    def measurement(match):
        before, after = match["before"], match["after"]
        left, right = _BOUNDS.get(before, before), _BOUNDS.get(after, after)
        op = "ambiguous" if left and right and left != right else left or right
        values.add((match["number"].replace(",", ""), match["unit"], op))
        return " "

    text = _MEASURE.sub(measurement, text)
    terms = {word if word in _STATES else _ENDING.sub("", word).casefold()
             for word in re.findall(r"[가-힣]+|[A-Za-z]+", text)}
    return Facts(codes, symbols, revisions, values, terms - _FILLER)


def _source_text(source):
    method = source.method_name + "()" if source.method_name else ""
    return " ".join((source.unit, source.section, source.subsection, source.class_name, method, source.manufacturer,
                     source.model_number, source.author, source.code))


def _check(claim, source, evidence, rows):
    if claim.alarms - evidence.alarms:
        return "ALARM_MISMATCH"
    if claim.symbols - evidence.symbols:
        return "IDENTIFIER_MISMATCH"
    if claim.revisions - {source.revision.casefold()}:
        return "REVISION_MISMATCH"
    if any(op == "ambiguous" for _, _, op in claim.values):
        return "AMBIGUOUS_CONDITION"
    if len(claim.values) > 1:
        return "SPLIT_CLAIM"
    for value in claim.values:
        reason = value_issue(value, evidence.values)
        if reason:
            return reason
    if claim.terms - evidence.terms:
        return "UNSUPPORTED_CLAIM"
    # Do not pool limits or states across separate rows of the same source.
    if rows and (claim.values or claim.terms & _STATES):
        if not any((not claim.values or claim.values == row.values)
                   and claim.terms <= row.terms and (claim.terms & _STATES) == (row.terms & _STATES)
                   and (len(evidence.alarms) <= 1 or claim.alarms == row.alarms)
                   and (len(evidence.symbols) <= 1 or claim.symbols <= row.symbols)
                   for row in rows):
            return "UNSUPPORTED_CLAIM"
    if not (claim.alarms or claim.symbols or claim.values or claim.terms or claim.revisions):
        return "UNSUPPORTED_CLAIM"
    return None


def _parse_line(line, key, sources):
    """Use the returned source IDs, never a client-supplied label-to-text mapping."""
    body, bracket, tail = line.partition("[")
    if not bracket:
        return "", [], "MISSING_CITATION"
    suffix = bracket + tail
    refs = list(_CITE.finditer(suffix))
    if (not refs or "]" in body or _CITE.sub("", suffix).strip(" \t.。")
            or any((m[1] and m[1] != key) or m[2] not in sources for m in refs)):
        return "", [], "INVALID_CITATION"
    if not body.strip():
        return "", [], "MISSING_CLAIM"
    return body.strip(), list(dict.fromkeys(m[2] for m in refs)), None


def verify_answer(key: str, snapshot: Snapshot, answer: str) -> dict:
    """Only validate references within the selected snapshot. Never echo draft or raw text."""
    lines = answer.splitlines()
    if len(answer) > 16000 or len(lines) > 64 or answer.count("[") > 128:
        raise ApiRequestError("Limit draft to 16000 characters, 64 lines and 128 citations")
    sources = snapshot.sources
    cited, issues = {}, []

    def result():
        status = "PASS"
        if issues:
            status = "HOLD" if all(i["code"] in _HOLDS for i in issues) else "REJECT"
        return {"status": status, "method": "rules", "issues": issues,
                "evidence_ids": [f"{key}.{label}" for label in cited]}

    claims = []
    for index, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        body, labels, error = _parse_line(line, key, sources)
        if error:
            issues.append({"line": index, "code": error})
            continue
        cited.update((label, sources[label]) for label in labels)
        claims.append((index, body, labels))
    if not claims:
        if not issues:
            issues.append({"code": "MISSING_CLAIM"})
        return result()
    if sum(len(s.code) for s in cited.values()) > 512000:
        issues.append({"code": "EVIDENCE_TOO_LARGE"})
        return result()
    problem = "revision_conflict" if snapshot.history else context_issue(cited.values(), by_unit=True)
    if problem:
        issues.append({"code": "REVISION_CONFLICT" if problem == "revision_conflict" else "VALUE_CONFLICT"})
        return result()

    warnings = policy_warnings(snapshot.query, cited.values(), snapshot.build, snapshot.commit)
    warnings.extend(policy_warnings(answer, cited.values(), snapshot.build, snapshot.commit))
    for warning in dict.fromkeys(warnings):
        issues.append({"code": warning})
    support = {}
    for label, source in cited.items():
        facts = _facts(_source_text(source))
        rows = []
        if len(facts.values) > 1 or len(facts.alarms) > 1 or facts.terms & _STATES:
            rows = [_facts(row) for row in _ROW.split(source.code) if row.strip()]
        support[label] = facts, rows

    # Do not let a valid citation for one alarm stand in for a second requested one.
    requested = alarms(snapshot.query)
    identifiers = [term for term in exact_terms(snapshot.query) if not ALARM.fullmatch(term)]
    if (requested - set().union(*(facts.alarms for facts, _ in support.values()))
            or any(not any(exact_hit((term,), _source_text(s)) for s in cited.values())
                   for term in identifiers)):
        issues.append({"code": "QUESTION_MISMATCH"})

    for index, body, labels in claims:
        if len([part for part in _SPLIT.split(body) if part.strip()]) > 1:
            issues.append({"line": index, "code": "SPLIT_CLAIM"})
            continue
        if not io_claim_supported(snapshot.query, body, (cited[label] for label in labels)):
            issues.append({"line": index, "code": "UNSUPPORTED_CLAIM"})
            continue
        claim = _facts(body)
        for label in labels:
            reason = _check(claim, cited[label], *support[label])
            if reason:
                issues.append({"line": index, "source_id": label, "code": reason})
    return result()
