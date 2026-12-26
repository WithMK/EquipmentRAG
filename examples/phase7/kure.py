"""Run real local weights on the disposable Phase 7 fixture. No production DB or LLM."""
import argparse
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import tempfile

from app import generations
from app.config import load_config
from app.embedding.embedding_service import LocalEmbeddingService
from app.quality_run import run
from examples.phase7.demo import CASES, IDENTIFIERS, populate


@contextmanager
def trial(profile, *, identifiers=False):
    """Build a disposable generation once. Keep the shared encoder alive until readers close."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve() / "trial"
        lab = load_config(populate(root, identifiers=identifiers))
        # Use only model/search settings. Never open the site's indexes or documents.
        search = replace(profile.search, mode="hybrid", lexical_backend="sqlite_fts5",
                         lexical_path=lab.search.lexical_path)
        cfg = replace(lab, embedding=profile.embedding, search=search,
                      generation_root=root / "generations")
        embedding = LocalEmbeddingService.shared(cfg.embedding)
        seal = generations.build(cfg, embedding=embedding)
        generations.switch(cfg, seal["id"])
        yield generations.active_config(cfg)


def check(profile, *, require_gpu=False, identifiers=False):
    with trial(profile, identifiers=identifiers) as cfg:
        report = run(cfg, IDENTIFIERS if identifiers else CASES, modes=("hybrid", "reranked"))
        profiles = report["profiles"]
        ranked = profiles["reranked"]
        failures = [name for name, result in profiles.items() if result["metrics"]["failed_ids"]]
        for key in ("embedding", "reranker"):
            status = ranked.get(key, {})
            if not status.get("loaded") or status.get("load_count") != 1:
                failures.append(f"{key}_load_count")
            if require_gpu and (status.get("fallback") or not str(status.get("device")).startswith("cuda")
                                or not status.get("effective_limit_mib")):
                failures.append(f"{key}_gpu")
        for result in profiles.values():
            del result["cases"]
        return {"profiles": profiles, "rerank_comparison": report["rerank_comparison"], "failed_checks": failures}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/qwen27b-32k.example.yaml")
    parser.add_argument("--reranker", choices=("base", "nano"))
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--identifiers", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config, resolve_generation=False, reranker=args.reranker)
    if config.search.reranker not in ("base", "nano") or not config.search.reranker_weight:
        parser.error("Choose a KURE profile with positive reranker_weight")
    result = check(config, require_gpu=args.require_gpu, identifiers=args.identifiers)
    print(json.dumps(result, indent=2))
    raise SystemExit(int(bool(result["failed_checks"])))
