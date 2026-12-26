"""Measure the running model profile on a disposable equipment corpus."""
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import tempfile
from time import perf_counter
from types import SimpleNamespace

from app.embedding.embedding_service import EmbeddingError, LocalEmbeddingService
from app.evaluation import EvaluationError
from app.quality import summarize
from app.quality_run import run, share_report
from app.retrieval.reranker import LocalCrossEncoderReranker, RerankerError
from deploy.profiles import detect_gpu, server_info
from examples.phase7.demo import IDENTIFIERS
from examples.phase7.kure import trial

MODES = ("hybrid", "reranked")
ROUNDS = (1, 3, 5)


class Timings:
    """Per-evaluation adapters, never applied to other requests in the same process."""

    def __init__(self):
        self.elapsed = Counter()
        self.calls = Counter()
        self.usage = None

    def _wrap(self, mode, stage, call):
        def timed(*args, **kwargs):
            start = perf_counter()
            try:
                result = call(*args, **kwargs)
                if stage == "llm":
                    self.usage = result.usage
                return result
            finally:
                self.elapsed[mode, stage] += (perf_counter() - start) * 1000
                self.calls[mode, stage] += 1
        return timed

    def instrument(self, mode, embedding, reranker, client):
        encoder = SimpleNamespace(dimension=embedding.dimension,
                                  embed_query=self._wrap(mode, "embedding", embedding.embed_query))
        if reranker:
            reranker = SimpleNamespace(score=self._wrap(mode, "reranker", reranker.score))
        if client:
            client = SimpleNamespace(chat=self._wrap(mode, "llm", client.chat))
        return encoder, reranker, client

    def summary(self, mode, rows):
        n = len(rows)
        encoder = self.elapsed[mode, "embedding"]
        ranker = self.elapsed[mode, "reranker"]
        # Context time also includes FTS, fusion, policy checks, and evidence assembly.
        rest = max(0, sum(row["context_ms"] for row in rows) - encoder - ranker)
        return dict(embedding_ms=round(encoder / n, 2), retrieval_ms=round(rest / n, 2),
                    reranker_ms=round(ranker / n, 2), embedding_calls=self.calls[mode, "embedding"],
                    reranker_calls=self.calls[mode, "reranker"])


def _answer(config):
    """One fixed question, using the ordinary citation verifier and the launcher-owned LLM settings."""
    if config.llm.model not in server_info(config.llm.provider)["models"]:
        return {"status": "unavailable"}
    case = json.loads(IDENTIFIERS.read_text(encoding="utf-8").splitlines()[0])
    if case["id"] != "i01":
        raise EvaluationError("식별자 시험 문항을 확인하세요.")
    case.update(answer_contains=["TK-A12"], answer_excludes=["TK-A12-P", "AX120"])
    path = config.generation_root.parent / "answer.jsonl"
    path.write_text(json.dumps(case), encoding="utf-8")
    timer = Timings()
    try:
        report = run(config, path, modes=("reranked",), answers=True, answer_tokens=512,
                     instrument=timer.instrument)
    except EvaluationError:
        return {"status": "provider_error"}
    row = report["profiles"]["reranked"]["cases"][0]
    answer = row["answer"]
    status = "passed" if answer["passed"] and not row["reasons"] else "failed"
    if "token_budget_exceeded" in answer["issues"]:
        status = "budget"
    elif "context_unavailable" in answer["issues"]:
        status = "no_evidence"
    return dict(status=status, evidence_tokens=row["context_tokens"],
                llm_ms=round(timer.elapsed["reranked", "llm"], 2) if timer.calls["reranked", "llm"] else None,
                prompt_tokens=timer.usage.prompt_tokens if timer.usage else None,
                completion_tokens=timer.usage.completion_tokens if timer.usage else None)


def _sample(models, gpu):
    # PyTorch reports process totals per GPU. Never sum the two model counters.
    counters = {}
    for model in models.values():
        status = model.resource_status()
        if "reserved_mib" in status:
            counters[str(status["gpu_index"])] = {
                key: status[key] for key in ("allocated_mib", "reserved_mib", "peak_reserved_mib")
            }
    return dict(free_mib=gpu["free"] if gpu else None, devices=counters)


def _growing(memory):
    """Flag consecutive growth in live allocations, not the allocator's reusable cache."""
    rounds = memory["rounds"]
    if len(rounds) < 3:
        return False
    common = set.intersection(*(set(r["devices"]) for r in rounds))
    for gpu in common:
        amounts = [r["devices"][gpu]["allocated_mib"] for r in rounds]
        if all(a < b for a, b in zip(amounts, amounts[1:])):
            return True
    return False


def _model_status(model, before, load_ms):
    now = model.resource_status()
    data = {k: now.get(k) for k in ("loaded", "device", "requested_device", "fallback", "load_count",
                                    "oom_count", "effective_limit_mib", "memory_unavailable", "batch_size")}
    return dict(data, warm=before["loaded"], load_ms=load_ms,
                new_loads=now["load_count"] - before["load_count"], new_oom=now["oom_count"] - before["oom_count"])


def _checks(models, timings, summary, answer):
    flags = []
    for name, m in models.items():
        if not m["loaded"] or m["new_loads"] != int(not m["warm"]):
            flags.append(name + "_load")
        if m["fallback"] or m["new_oom"]:
            flags.append(name + "_memory")
        if (m["requested_device"] or "").startswith("cuda") and (
                not (m["device"] or "").startswith("cuda") or not m["effective_limit_mib"] or m["memory_unavailable"]):
            flags.append(name + "_gpu")
        if not timings["reranked"][name + "_calls"]:
            flags.append(name + "_unused")
    if any(item["failed"] for item in summary["profiles"].values()):
        flags.append("quality")
    if summary["rerank_comparison"]["regressions"]:
        flags.append("regression")
    if answer["status"] not in ("passed", "off"):
        flags.append("answer")
    return flags


def diagnose(cfg, rounds, with_llm, progress):
    if type(rounds) is not int or rounds not in ROUNDS or type(with_llm) is not bool:
        raise ValueError("진단 반복 횟수와 답변 검증 설정을 확인하세요.")
    if cfg.search.reranker not in ("nano", "base") or not cfg.search.reranker_weight:
        raise ValueError("모델 관리에서 KURE Nano 또는 Base를 켜고 재정렬 가중치를 확인한 뒤 재시작하세요.")
    models = dict(embedding=LocalEmbeddingService.shared(cfg.embedding),
                  reranker=LocalCrossEncoderReranker.shared(cfg))
    if models["reranker"] is None:
        raise ValueError("KURE 설정을 확인하세요.")
    n = len(IDENTIFIERS.read_text(encoding="utf-8").splitlines())
    per_round = len(MODES) * n
    total = 3 + rounds * per_round + int(with_llm)
    progress(0, total)
    before = {name: model.resource_status() for name, model in models.items()}
    used = []

    def sample_gpu():
        gpu = detect_gpu()
        if gpu:
            used.append(gpu["total"] - gpu["free"])
        return gpu

    memory = {"before": _sample(models, sample_gpu()), "rounds": []}
    load_times = {}
    for i, (name, model) in enumerate(models.items(), 1):
        start = perf_counter()
        try:
            model.load()
        except (EmbeddingError, RerankerError, ImportError) as exc:
            label = "BGE-M3" if name == "embedding" else "KURE"
            raise ValueError(f"{label} 로딩 실패. 로컬 모델 파일과 실행 장치, 패키지를 확인하세요.") from exc
        load_times[name] = round((perf_counter() - start) * 1000, 2)
        progress(i, total)
        sample_gpu()
    timer = Timings()
    changes = Counter()
    rows = {mode: [] for mode in MODES}
    with trial(cfg, identifiers=True) as lab:
        progress(3, total)
        sample_gpu()
        for index in range(rounds):
            def advance(mode, done, count):
                progress(3 + index * per_round + MODES.index(mode) * count + done, total)
                sample_gpu()

            report = run(lab, IDENTIFIERS, modes=MODES, instrument=timer.instrument, progress=advance)
            for mode in MODES:
                rows[mode].extend(report["profiles"][mode]["cases"])
            changes.update({key: len(value) for key, value in report["rerank_comparison"].items()})
            memory["rounds"].append(_sample(models, sample_gpu()))
        answer = {"status": "off"}
        if with_llm:
            answer = _answer(replace(lab, llm=cfg.llm))
            progress(total, total)
    memory["after"] = _sample(models, sample_gpu())
    memory["sampled_peak_used_mib"] = max(used, default=None)
    statuses = {k: _model_status(v, before[k], load_times[k]) for k, v in models.items()}
    stages = {mode: timer.summary(mode, items) for mode, items in rows.items()}
    profiles = {mode: dict(metrics=summarize(items), cases=items) for mode, items in rows.items()}
    summary = share_report(dict(profiles=profiles))
    summary["rerank_comparison"] = {key: changes[key] for key in ("improvements", "regressions")}
    checks = _checks(statuses, stages, summary, answer)
    if _growing(memory):
        checks.append("growth")
    summary.update(format="equipment-diagnostics-v1", rounds=rounds, ranker=cfg.search.reranker,
                   models=statuses, stages=stages, memory=memory, answer=answer, warnings=checks)
    return summary, profiles


def remember(state, summary):
    """Keep one aggregate baseline across restarts. Never read arbitrary fields back into an export."""
    path = state / "diagnostics.json"
    ranked = summary["profiles"]["reranked"]
    current = dict(format=summary["format"], ranker=summary["ranker"], rounds=summary["rounds"],
                   hit_at_1=ranked["hit_at_1"], recall=ranked["context_recall"],
                   p95_ms=ranked["p95_context_ms"], cases=ranked["cases"], failed=ranked["failed"])
    # Older baselines contain only the original quality and P95 measurements.
    stage = summary.get("stages", {}).get("reranked", {})
    extra = dict(embedding_calls=stage.get("embedding_calls"), embedding_ms=stage.get("embedding_ms"),
                 mean_context_tokens=ranked.get("mean_context_tokens"))

    def numeric(v):
        return type(v) in (int, float) and 0 <= v < math.inf

    try:
        if not path.is_symlink() and path.is_file() and path.stat().st_size <= 4096:
            with path.open("rb") as file:
                prior = json.loads(file.read(4096))
            if (isinstance(prior, dict) and prior.get("format") == current["format"]
                    and prior.get("ranker") in ("nano", "base") and prior.get("rounds") in ROUNDS
                    and all(numeric(prior[k]) for k in current if k not in ("format", "ranker"))):
                summary["previous"] = {key: prior[key] for key in current}
                summary["previous"].update({key: prior[key] for key in extra if numeric(prior.get(key))})
    except (KeyError, OSError, ValueError, OverflowError, RecursionError):
        pass
    current.update({key: value for key, value in extra.items() if numeric(value)})
    try:
        with tempfile.NamedTemporaryFile(dir=state, delete=False) as temp:
            staged = Path(temp.name)
        try:
            staged.write_text(json.dumps(current, allow_nan=False), encoding="utf-8")
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
    except OSError:
        summary["warnings"].append("history")
