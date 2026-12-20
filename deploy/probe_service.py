"""Loopback-only EquipmentRAG warm-up, concurrency and soak test. No query logging."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import math
import os
from pathlib import Path
import threading
import time
from uuid import uuid4


class ProbeFailure(RuntimeError):
    pass


def post(port, path, payload, key, timeout):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        headers = {"Content-Type": "application/json", "X-Request-ID": uuid4().hex}
        if key:
            headers["Authorization"] = "Bearer " + key
        client.request("POST" if payload is not None else "GET", path,
                       json.dumps(payload).encode() if payload is not None else None, headers)
        response = client.getresponse()
        if response.status != 200:
            raise ProbeFailure("http_" + str(response.status))
        data = json.loads(response.read(2**20 + 1))
        if not isinstance(data, dict):
            raise ProbeFailure("bad_response")
        return data
    except (http.client.HTTPException, OSError, ValueError) as exc:
        raise ProbeFailure("transport_or_json") from exc
    finally:
        client.close()


def percentile(histogram, fraction):
    rank = math.ceil(sum(histogram.values()) * fraction)
    for value in sorted(histogram):
        rank -= histogram[value]
        if rank <= 0:
            return value
    return None


def run(*, query, kind, port, users, seconds, interval, timeout, target_ms,
        key, version, emit, check_answer=False, expected_files=()):
    if (not 1 <= port <= 65535 or not 1 <= users <= 12 or not query.strip()
            or not all(math.isfinite(n) and n > 0 for n in (seconds, interval, timeout, target_ms))
            or interval > 60 or not version):
        raise ValueError("Invalid probe options")
    request = {"source_type": kind, "query": query.strip()}
    types = {"code", "document"} if kind == "all" else {kind}
    errors = Counter()
    latency = Counter()
    scope = None

    def call(path, payload):
        return post(port, path, payload, key, timeout)

    def warmup():
        health = call("/health", None)
        if (health.get("service") != "EquipmentRAG" or health.get("api_version") != "v1"
                or health.get("release_version") != version or health.get("status") != "ok"
                or health.get("read_auth") is not bool(key)):
            raise ProbeFailure("version_or_auth")
        current = call("/v1/scope", {}).get("scope") if key else None
        if key and (not isinstance(current, dict) or not current.get("generation")):
            raise ProbeFailure("scope_missing")
        probe = call("/v1/ready", dict(request, check_answer=check_answer))
        if probe.get("status") != "ready" or probe.get("release_version") != version:
            raise ProbeFailure("not_ready")
        return current

    def sample(barrier):
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            return "barrier_timeout"
        start = time.monotonic()
        try:
            data = call("/v1/retrieve", dict(request, top_k=5))
            elapsed = math.ceil(1000 * (time.monotonic() - start))
            if data.get("scope") != scope or data.get("query") != request["query"]:
                raise ProbeFailure("scope_or_query")
            rows = data.get("sources")
            if (not isinstance(rows, list) or not 1 <= len(rows) <= 5 or data.get("result_count") != len(rows)
                    or not all(isinstance(row, dict) for row in rows)
                    or not types <= {row.get("source_type") for row in rows}
                    or not set(expected_files) <= {row.get("file_name") for row in rows}):
                raise ProbeFailure("missing_evidence")
            return elapsed
        except ProbeFailure as exc:
            return str(exc)

    scope = warmup()
    start = time.monotonic()
    report_at = start + 60
    rounds = 0

    def report(final):
        elapsed = time.monotonic() - start
        p95 = percentile(latency, .95)
        result = dict(version=version, duration_s=round(elapsed, 3), requested_s=seconds,
                      users=users, rounds=rounds, successes=sum(latency.values()), errors=dict(errors),
                      p50_ms=percentile(latency, .5), p95_ms=p95, p99_ms=percentile(latency, .99),
                      target_ms=target_ms, final=final,
                      passed=final and elapsed >= seconds and not errors and p95 is not None and p95 <= target_ms)
        emit(result)
        return result

    with ThreadPoolExecutor(max_workers=users) as pool:
        while time.monotonic() - start < seconds or not rounds:
            barrier = threading.Barrier(users, timeout=timeout)
            for value in pool.map(sample, [barrier] * users):
                if isinstance(value, int):
                    latency[value] += 1
                else:
                    errors[value] += 1
            rounds += 1
            now = time.monotonic()
            if now > report_at + 60:
                errors["sampling_gap"] += 1
            if now >= report_at:
                try:
                    if warmup() != scope:
                        raise ProbeFailure("scope_changed")
                except ProbeFailure as exc:
                    errors[str(exc)] += 1
                report(False)
                report_at = now + 60
            time.sleep(max(0, min(interval, start + seconds - time.monotonic())))
    try:
        if warmup() != scope:
            raise ProbeFailure("scope_changed")
    except ProbeFailure as exc:
        errors[str(exc)] += 1
    return report(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-type", choices=("code", "document", "all"), default="all")
    parser.add_argument("--expect-file", action="append", default=[])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--users", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--interval", type=float, default=1)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--target-ms", type=int, default=2000)
    parser.add_argument("--check-answer", action="store_true")
    args = parser.parse_args()
    version = (Path(__file__).resolve().parents[1] / "VERSION").read_text().strip()
    query = args.query_file.read_text(encoding="utf-8-sig")
    with args.output.open("x", encoding="utf-8") as output:
        def emit(row):
            text = json.dumps(row, sort_keys=True)
            print(text, flush=True)
            print(text, file=output, flush=True)
        try:
            result = run(query=query, kind=args.source_type, port=args.port, users=args.users,
                         seconds=args.seconds, interval=args.interval, timeout=args.timeout,
                         target_ms=args.target_ms, key=os.environ.get("EQUIPMENT_RAG_PROBE_KEY", ""),
                         version=version, emit=emit, check_answer=args.check_answer,
                         expected_files=args.expect_file)
        except ProbeFailure as exc:
            emit({"final": True, "passed": False, "warmup_error": str(exc)})
            return 1
        return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
