"""Offline evidence scoring. Reports contain case IDs and numbers, never source bodies."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import math

from app.agent_context import context_size, evidence_item
from app.evaluation import EvaluationCase, EvaluationError, _matches, _parse_case, _parse_expected, read_cases

_POSITIVE = {"SUCCESS", "HISTORICAL_REFERENCE"}
_STATUSES = _POSITIVE | {"NO_EVIDENCE", "INSUFFICIENT_EVIDENCE", "REVISION_CONFLICT", "VALUE_CONFLICT"}
_WARNINGS = {"DEPLOYMENT_UNCONFIRMED", "COMMIT_UNCONFIRMED",
             "INSTALLED_MODEL_UNCONFIRMED", "MATCHING_REFERENCE_MISSING"}


@dataclass(frozen=True)
class QualityCase(EvaluationCase):
    status: str
    warnings: tuple[str, ...]
    forbidden: tuple[dict, ...]
    answer_contains: tuple[str, ...]
    answer_excludes: tuple[str, ...]


def _parse_quality(value, line):
    if not isinstance(value, dict):
        raise EvaluationError(f"Expected object on line {line}")
    data = dict(value)
    status = data.pop("status", "SUCCESS")
    if not isinstance(status, str) or status not in _STATUSES:
        raise EvaluationError(f"Unknown status on line {line}")
    negative = status not in _POSITIVE
    forbidden = data.pop("forbidden", [])
    if not isinstance(forbidden, list):
        raise EvaluationError(f"Invalid forbidden matchers on line {line}")
    arrays = {}
    for name in ("warnings", "answer_contains", "answer_excludes"):
        items = data.pop(name, [])
        if not isinstance(items, list) or any(not isinstance(s, str) or not s.strip() for s in items):
            raise EvaluationError(f"Invalid {name} on line {line}")
        arrays[name] = tuple(s.strip() for s in items)
    if not set(arrays["warnings"]) <= _WARNINGS:
        raise EvaluationError(f"Unknown warning on line {line}")
    if negative:
        data.setdefault("expected", [])
    case = _parse_case(data, line, allow_empty=negative)
    if negative and case.expected:
        raise EvaluationError(f"A hold must have no expected evidence on line {line}")
    if (status != "SUCCESS" or arrays["warnings"]) and (arrays["answer_contains"] or arrays["answer_excludes"]):
        raise EvaluationError(f"Cannot test generated text on a hold, warning or historical case on line {line}")
    return QualityCase(**vars(case), status=status, **arrays,
                       forbidden=tuple(_parse_expected(m, line, i) for i, m in enumerate(forbidden, 1)))


def load_cases(path):
    return read_cases(path, _parse_quality)


def _hits(matchers, sources):
    # Single matcher cannot borrow a phrase from a different source.
    return [i for i, matcher in enumerate(matchers, 1) if any(_matches(s, matcher) for s in sources)]


def score(case, candidates, result, elapsed_ms, top_k):
    by_id = {s.source_id: s for s in candidates}
    by_rank = {s.source_id: i for i, s in enumerate(candidates, 1)}
    returned = [replace(by_id[item["source_id"]], code=item.get("text", item.get("code", "")))
                for item in result["sources"]]
    ranks = [i for i, src in enumerate(candidates, 1) if any(_matches(src, m) for m in case.expected)]
    found = _hits(case.expected, candidates)
    kept = _hits(case.expected, returned)
    missing = sorted(set(range(1, len(case.expected) + 1)) - set(found))
    lost = sorted(set(found) - set(kept))
    forbidden = _hits(case.forbidden, candidates)
    warnings = result["policy"]["warnings"]
    reasons = []
    if missing:
        reasons.append("retrieval_miss")
    if lost:
        reasons.append("evidence_lost")
    if forbidden:
        reasons.append("forbidden_source")
    if result["status"] != case.status or (not case.expected and returned):
        reasons.append("unexpected_status")
    if set(warnings) != set(case.warnings):
        reasons.append("unexpected_warnings")
    # Size before and after on exactly the same wire format, including identifiers.
    key = result["retrieval_id"] or "0" * 32
    raw = [evidence_item(s, s.code, key) for s in candidates]
    selected = [evidence_item(by_id[s.source_id], by_id[s.source_id].code, key) for s in returned]
    domains = {}
    for i, matcher in enumerate(case.expected, 1):
        domain = matcher.get("domain") or ("code" if matcher.get("source_type") == "code" else None)
        if domain:
            domains.setdefault(domain, []).append(i)
    return dict(id=case.case_id, top_k=top_k, expected=len(case.expected),
                first_rank=ranks[0] if ranks else None, retrieved=found, retained=kept, lost=lost,
                missing=missing, forbidden=forbidden, status=result["status"], warnings=warnings,
                reasons=reasons, domain_targets=domains, context_ms=round(elapsed_ms, 3),
                candidates=len(candidates), selected=len(returned),
                ranked_domains=[s.domain or "unclassified" for s in candidates],
                selected_ranks=[by_rank[s.source_id] for s in returned],
                candidate_tokens=context_size(raw)[1] if raw else 0,
                selected_original_tokens=context_size(selected)[1] if selected else 0,
                context_tokens=result["stats"]["estimated_tokens"])


def ratio(num, den):
    return num / den if den else None


def summarize(rows):
    positive = [r for r in rows if r["expected"]]
    n = len(positive)
    holds = [r for r in rows if not r["expected"]]
    answers = [r for r in rows if "answer" in r]
    mixed = [r for r in positive if len(r["domain_targets"]) > 1]
    retrieved = sum(len(r["retrieved"]) for r in positive)
    retained = sum(len(r["retained"]) for r in positive)
    total = sum(r["expected"] for r in positive)
    # Giving zero evidence to a user never counts as token savings.
    delivered = [r for r in positive if r["selected"]]
    before = sum(r["candidate_tokens"] for r in delivered)
    selected = sum(r["selected_original_tokens"] for r in delivered)
    after = sum(r["context_tokens"] for r in delivered)
    times = sorted(r["context_ms"] for r in rows)
    domains = {}
    for r in positive:
        for domain, targets in r["domain_targets"].items():
            counts = domains.setdefault(domain, dict(expected=0, retrieved=0, retained=0))
            counts["expected"] += len(targets)
            for metric in ("retrieved", "retained"):
                counts[metric] += len(set(targets) & set(r[metric]))
    return dict(
        cases=len(rows), positive_cases=n, hold_cases=len(holds), answer_cases=len(answers),
        hit_at_1=ratio(sum(r["first_rank"] == 1 for r in positive), n),
        hit_at_k=ratio(sum(bool(r["first_rank"]) for r in positive), n),
        recall_at_k=ratio(retrieved, total),
        mrr=ratio(sum(1 / r["first_rank"] for r in positive if r["first_rank"]), n),
        complete_at_k=ratio(sum(not r["missing"] for r in positive), n),
        context_recall=ratio(retained, total),
        context_complete=ratio(sum(len(r["retained"]) == r["expected"] for r in positive), n),
        mixed_cases=len(mixed),
        mixed_context_complete=ratio(sum(len(r["retained"]) == r["expected"] for r in mixed), len(mixed)),
        retention=ratio(sum(len(set(r["retrieved"]) & set(r["retained"])) for r in positive), retrieved),
        hold_pass_rate=ratio(sum(not r["reasons"] for r in holds), len(holds)),
        answer_pass_rate=ratio(sum(r["answer"]["passed"] for r in answers), len(answers)),
        forbidden_cases=sum(bool(r["forbidden"]) for r in rows),
        expected=total, retrieved=retrieved, retained=retained, by_domain=domains,
        delivered_cases=len(delivered), mean_context_tokens=ratio(after, len(delivered)),
        mean_candidate_tokens=ratio(before, len(delivered)),
        mean_selected_original_tokens=ratio(selected, len(delivered)),
        total_token_savings=ratio(before - after, before),
        compression_savings=ratio(selected - after, selected),
        p95_context_ms=times[math.ceil(len(times) * .95) - 1],
        failures=dict(Counter(reason for r in rows for reason in r["reasons"])),
        failed_ids=[r["id"] for r in rows if r["reasons"]],
    )


def compare(previous, current):
    """Match individual targets by case, so a gain elsewhere cannot hide a regression."""
    if len(previous) != len(current):
        raise EvaluationError("Baseline case count mismatch")
    regressions, improvements = {}, {}
    for old, new in zip(previous, current):
        if any(old[k] != new[k] for k in ("id", "top_k", "expected")):
            raise EvaluationError("Incompatible baseline cases or effective top_k")
        for a, b, changes in ((old, new, regressions), (new, old, improvements)):
            changed = [name for name in ("retrieved", "retained") if set(a[name]) - set(b[name])]
            if (a["first_rank"] or 101) < (b["first_rank"] or 101):
                changed.append("first_rank")
            if set(b["forbidden"]) - set(a["forbidden"]):
                changed.append("forbidden")
            changed.extend(sorted(set(b["reasons"]) - set(a["reasons"])))
            if changed:
                changes[a["id"]] = changed
    return {"regressions": regressions, "improvements": improvements}
