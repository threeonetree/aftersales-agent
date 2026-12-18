"""Validate or evaluate the frozen RAG/tool pilot; no API calls by default."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

from evals.benchmark.assets import ASSETS, ROOT, fingerprint, load_assets, load_dataset
from evals.benchmark.retrieval import FrozenRetriever
from evals.benchmark.runner import evaluate
from evals.benchmark.scoring import score_answer
from evals.benchmark.schema import Dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["validate", "retrieval", "replay", "live"], default="validate")
    parser.add_argument("--suite", choices=["rag", "tools", "both"], default="both")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    parser.add_argument("--strategy", choices=["bm25", "vector", "hybrid"], default="bm25")
    parser.add_argument("--tokenizer", choices=["cjk-bigram-v1", "whitespace-v1"], default="cjk-bigram-v1")
    parser.add_argument("--context-source", choices=["retrieved", "oracle"], default="retrieved")
    parser.add_argument("--allow-embedding-calls", action="store_true")
    parser.add_argument("--judge", action="store_true", help="Additional independent model scoring calls; human review remains required")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--assets", type=Path, default=ASSETS, help="Reviewed snapshot directory")
    parser.add_argument("--cases", type=Path, nargs="+", help="Optional reviewed datasets, including private held-out files")
    parser.add_argument("--case-id", nargs="+", help="Only run these case IDs; validate the whole supplied dataset first")
    args = parser.parse_args()
    if args.mode == "retrieval" and args.suite != "rag":
        parser.error("Retrieval mode requires --suite rag")
    if args.judge and args.mode != "live":
        parser.error("--judge is only meaningful with live targets")
    if args.context_source == "oracle" and (args.mode != "live" or args.suite != "rag"):
        parser.error("Oracle contexts are only for --suite rag --mode live generator diagnosis")
    assets = load_assets(args.assets)
    files = args.cases or [ASSETS.parent / name for name in ("rag_cases.json", "tool_cases.json")]
    datasets = [load_dataset(path, assets) for path in files]
    combined = Dataset(version="combined", purpose="Cross-file ID and scenario-group validation", cases=[c for d in datasets for c in d.cases])
    selected_ids = set(args.case_id or [])
    unknown_ids = selected_ids - {case.id for case in combined.cases}
    if unknown_ids:
        parser.error("Unknown case IDs: " + ", ".join(sorted(unknown_ids)))
    cases = [case for case in combined.cases
             if (args.suite == "both" or case.suite == args.suite) and (args.split == "all" or case.split == args.split)
             and (not selected_ids or case.id in selected_ids)]
    if not cases:
        parser.error("No cases match this selection; the pilot has development cases only")
    for case in cases:
        if not score_answer(case.gold, case.gold.reference_answer)["answer_smoke_passed"]:
            raise ValueError(f"Reference answer does not satisfy its own smoke rubric: {case.id}")
    if args.mode == "validate":
        print(json.dumps({"validated_cases": len(cases), "chunks": len(assets["chunks"]),
                          "active_tools": len(assets["registry"]["tools"]), "model_calls": 0,
                          "review_pending": sum(c.review_status == "pending" for c in cases)}, ensure_ascii=False, indent=2))
        return 0
    needs_retrieval = any(c.suite == "rag" for c in cases) and args.context_source == "retrieved"
    needs_embedding = needs_retrieval and args.strategy != "bm25"
    if needs_embedding and not args.allow_embedding_calls:
        parser.error("Vector/hybrid retrieval calls paid APIs; explicitly add --allow-embedding-calls")
    model = embedding = judge = setup_error = model_settings = None
    if args.mode == "live" or needs_embedding:
        try:
            from evals.benchmark.live_model import chat_client, embedding_client, load_chat_settings
            if args.mode == "live":
                model_settings = load_chat_settings()
                model = chat_client(model_settings)
                judge = chat_client(model_settings) if args.judge else None
            if needs_embedding:
                embedding = embedding_client()
        except Exception as error:
            setup_error = error
    retriever = None
    try:
        if setup_error is None and needs_retrieval:
            try:
                retriever = FrozenRetriever(assets["chunks"], strategy=args.strategy, tokenizer=args.tokenizer, embedding=embedding)
            except Exception as error:
                setup_error = error
        output = args.output or ROOT / "evals/results" / f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{args.mode}"
        summary = evaluate(cases, assets, retriever, output, mode=args.mode, context_source=args.context_source,
                           model=model, judge_model=judge, setup_error=setup_error,
                           run_config={"strategy": args.strategy, "tokenizer": args.tokenizer,
                                       "target_model": getattr(model, "model_name", None),
                                       "embedding_model": getattr(embedding, "model", None),
                                       "judge_model": getattr(judge, "model_name", None), "max_model_calls_per_tool_case": 4,
                                       "max_tool_calls_per_case": 6, "dataset_hashes": {str(p): fingerprint(p) for p in files},
                                       "tool_policy_version": "bounded-v2-final-answer-reserved",
                                       "selected_case_ids": sorted(selected_ids) if selected_ids else None,
                                       "dataset_versions": [d.version for d in datasets], "hash_policy": assets["manifest"]["hash_policy"],
                                       "asset_manifest_sha256": fingerprint(args.assets / "manifest.json"),
                                       "model_config_sha256": fingerprint(ROOT / "config/rag.yml"),
                                       "chat_config": model_settings.public() if model_settings else None})
        print(json.dumps({**summary, "output": str(output)}, ensure_ascii=False, indent=2))
        return 2 if summary["failed"] or summary["not_run"] or summary["judge_errors"] else 0
    finally:
        if retriever:
            retriever.close()


if __name__ == "__main__":
    raise SystemExit(main())
