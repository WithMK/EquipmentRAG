"""Disposable four-domain lab. Only SQLite FTS is scored. No downloads or LLM calls."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import tempfile

from app.agent_context import Budget
from app.config import load_config
from app.document_indexer import IncrementalDocumentIndexer
from app.indexer import IncrementalSourceIndexer
from app.quality_run import run
from app.retrieval.sqlite_fts import SQLiteFtsStore
from examples.r0.fts_baseline import _DiscardVectors, _UnusedEmbedding

CASES = Path(__file__).with_name("cases.jsonl")


IDENTIFIERS = CASES.with_name("identifiers.jsonl")


def populate(root, *, identifiers=False):
    """Synthetic data only. Model numbers, decisions and alarm numbers are fictitious."""
    for name in ("config", "code", "docs/01_Work", "docs/02_Equipment", "docs/03_Reference"):
        (root / name).mkdir(parents=True)
    path = root / "config/hybrid.yaml"
    shutil.copyfile(CASES.parents[1] / "r0/config/hybrid.yaml", path)
    (root / "code/Loader.cs").write_text(
        "namespace Demo;\npublic class Loader\n{\n"
        "    public bool CheckVacuum(bool sensor)\n    {\n"
        "        // 진공 감지 실패 E-731 협의 반영\n        return sensor;\n    }\n}\n", encoding="utf-8")

    def add(name, text, metadata):
        file = root / "docs" / (name + ".md")
        file.write_text(text, encoding="utf-8")
        file.with_name(file.name + ".metadata.yaml").write_text("project: lab\n" + metadata, encoding="utf-8")

    add("01_Work/meeting", "회의일: 2026-12-01\n작성자: 모의담당\n\n"
        "PreHeating 삭제 사유는 히팅 통합. 협력업체 합의 후 진공 감지 변경 요청.\n\n"
        "다음 회의는 별도 회의실에서 진행하기로 했다.", "revision: note\ndocument_type: meeting\n")
    for rev, status, body in (
        ("v2.8", "obsolete", "PreHeating 이후 PreAlign 이송"),
        ("v2.9", "active", "PreAlign 4분할 제품 4개 동시 공급, Table로 1개씩 이송.\n\n"
         "PreHeating 삭제. 시퀀스 개정 변경. 진공 감지 실패 E-731 반영.\n\n"
         "편집자는 용어집의 표기 관례를 참고한다."),
        ("v3.0", "review", "PreAlign 이송 방식 변경 검토"),
    ):
        add("02_Equipment/Sequence_" + rev, body, "document_id: seq\ndocument_status: " + status + "\n")
    add("02_Equipment/Motor", "형번: TK-A12\n제조사: 모의\n장착된 모터 사양",
        "revision: r3\ndocument_status: active\n")
    for suffix, torque in (("", 3), ("-P", 8)):
        model = "TK-A12" + suffix
        add("03_Reference/" + model, f"형번: {model}\n제조사: 모의\n모터 정격 토크 {torque} Nm",
            "revision: r1\n")
    if identifiers:
        for axis, model, rev, status in (
            ("AX12", "TK-A12", "v2.9", "active"), ("AX120", "TK-A12-P", "v2.9", "active"),
            ("AX12", "TK-A12-P", "v2.8", "obsolete"), ("AX12", "TK-A12-P", "v3.0", "review"),
            ("AX17", "TK-B17", "v2.9", "active"), ("AX18", "TK-B18", "v2.9", "active"),
        ):
            add(f"02_Equipment/Drive-{axis}_{rev}", f"유닛: {axis}\n형번: {model}\n제조사: 모의\n{axis} 이송 모터 장착 목록",
                f"document_id: drive-{axis}\nrevision: {rev}\ndocument_status: {status}\n")
        add("03_Reference/Manual", "형번: TK-B17\n제조사: 모의\n최대 17 Nm", "revision: r1\n")
        for name, body in (("input", "DI_12는 진공 감지 입력 ON"), ("output", "DO12 출력 OFF"),
                           ("near", "DI120 진공 감지 입력 OFF"), ("padded", "DI-012 입력 OFF"),
                           ("alarm", "ALM_204 조치 확인"), ("nearalarm", "ALM-2040 조치 해제")):
            add("02_Equipment/" + name, body, f"document_id: {name}\nrevision: r1\ndocument_status: active\n")
    return path


@contextmanager
def lab(*, identifiers=False):
    with tempfile.TemporaryDirectory() as tmp:
        cfg = load_config(populate(Path(tmp) / "lab", identifiers=identifiers))
        store = SQLiteFtsStore(cfg.search.lexical_path)
        try:
            for indexer in (IncrementalSourceIndexer, IncrementalDocumentIndexer):
                indexer(cfg, embedding=_UnusedEmbedding(), vector_store=_DiscardVectors(), lexical_store=store).run()
        finally:
            store.close()
        yield cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-tokens", type=int, default=4000)
    parser.add_argument("--no-compression", action="store_true")
    parser.add_argument("--identifiers", action="store_true")
    args = parser.parse_args()
    with lab(identifiers=args.identifiers) as config:
        result = run(config, IDENTIFIERS if args.identifiers else CASES, modes=["lexical"],
                     budget=Budget(max_tokens=args.max_tokens, compression=not args.no_compression))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(int(bool(result["profiles"]["lexical"]["metrics"]["failed_ids"])))
