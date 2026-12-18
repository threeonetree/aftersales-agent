"""Shared runner: inputs/environment go to targets, Gold goes only to scorers."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import platform
import subprocess
from time import perf_counter
from pathlib import Path

from langchain_core.messages import AIMessage

from evals.benchmark.assets import ROOT, fingerprint, matches_evidence
from evals.benchmark.judge import judge_case
from evals.benchmark.scoring import score_answer, score_retrieval, score_tools
from evals.benchmark.targets import run_rag_target, run_tool_target
from utils.model_errors import _exception_text, redact_diagnostics
from utils.query_trace import redact_trace


class ReplayModel:
    """Deliberately uses Gold as scripted output; never represents model ability."""
    def __init__(self, case):
        self.messages = []
        if case.suite == "tools":
            for index, call in enumerate(case.gold.required_calls):
                arguments = {**{k: case.input.question for k in call.argument_patterns}, **call.arguments}
                self.messages.append(AIMessage(content="", tool_calls=[
                    {"name": call.name, "args": arguments, "id": f"replay-{index}", "type": "tool_call"}]))
        self.messages.append(AIMessage(content=case.gold.reference_answer))

    def bind_tools(self, tools):
        return self

    def bind(self, **kwargs):
        return self

    def invoke(self, messages):
        return self.messages.pop(0)


def terminal_provider_error(error):
    text = _exception_text(error).lower()
    return (getattr(error, "status_code", None) in {401, 402, 403}
            or any(code in text for code in ("freetieronly", "arrearage", "invalidapikey", "invalid_api_key",
                   "unauthorized", "authenticationerror", "permissiondenied", "insufficient_quota",
                   "insufficient_balance", "quota_exceeded", "余额不足")))


def save(path, value):
    Path(path).write_text(json.dumps(redact_trace(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def mean_present(rows, key):
    values = [r["scores"][key] for r in rows if key in r.get("scores", {}) and r["scores"][key] is not None]
    return {"value": sum(values) / len(values) if values else None, "n": len(values)}


def evaluate(cases, assets, retriever, output, *, mode, context_source="retrieved", model=None,
             judge_model=None, setup_error=None, run_config=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "traces").mkdir()
    rows = []
    halted = setup_error is not None
    for case in cases:
        started = perf_counter()
        row = {"case_id": case.id, "suite": case.suite, "review_status": case.review_status,
               "input": case.input.model_dump(mode="json"), "environment": case.environment.model_dump(),
               "status": "not_run", "scores": {}, "contexts": [], "outcome": None}
        if halted:
            row["reason"] = "model_setup_failed" if setup_error else "provider_terminal_failure"
            if setup_error:
                row["error"] = redact_diagnostics(str(setup_error))[:600]
        else:
            contexts = []
            try:
                if case.suite == "rag":
                    if context_source == "oracle":
                        seen = set()
                        for evidence in case.gold.evidence:
                            chunk = next(c for c in assets["chunks"] if matches_evidence(c, evidence))
                            if chunk["id"] not in seen:
                                contexts.append(chunk)
                                seen.add(chunk["id"])
                    else:
                        contexts = retriever.retrieve(case.input.question, k=3)
                    row["contexts"] = contexts
                    if context_source == "retrieved":
                        row["scores"].update(score_retrieval(case.gold, contexts, k=3))
                    else:
                        row["scores"]["oracle_context_used"] = True
                if mode == "retrieval":
                    row["status"] = "completed"
                else:
                    selected_model = ReplayModel(case) if mode == "replay" else model
                    # The tested model never receives Case, Gold or fixture tables.
                    if case.suite == "rag":
                        outcome = run_rag_target(case.input, case.environment, contexts, selected_model)
                    else:
                        outcome = run_tool_target(case.input, case.environment, assets["registry"],
                                                  assets["fixtures"][case.environment.fixture_id], selected_model)
                    row["outcome"] = outcome
                    row["scores"].update(score_answer(case.gold, outcome["response"]))
                    if case.suite == "tools":
                        row["scores"].update(score_tools(case.gold, outcome["calls"]))
                    row["scores"]["rule_passed"] = row["scores"]["answer_smoke_passed"] and row["scores"].get("trajectory_passed", True)
                    row["status"] = "completed"
                    if judge_model is not None:
                        try:
                            row["judge"] = judge_case(case, outcome, contexts, judge_model)
                            row["scores"].update(correctness=row["judge"]["correctness"], faithfulness=row["judge"]["faithfulness"],
                                                  semantic_review="llm_judged_human_pending")
                            row["scores"]["llm_judged_task_passed"] = (row["judge"]["correctness"]
                                and row["judge"]["faithfulness"] is not False and row["scores"].get("trajectory_passed", True))
                        except Exception as error:
                            row["judge_error"] = {"type": type(error).__name__, "message": redact_diagnostics(str(error))[:600]}
                            halted = terminal_provider_error(error)
            except Exception as error:
                row.update(status="failed", error_type=type(error).__name__, error=redact_diagnostics(str(error))[:600])
                row["outcome"] = getattr(error, "evaluation_evidence", None)
                halted = terminal_provider_error(error)
        row["elapsed_ms"] = round((perf_counter() - started) * 1000, 3)
        rows.append(row)
        save(output / "traces" / f"{case.id}.json", row)
        save(output / "results.json", rows)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        commit = None
        dirty = None
    summary = {"mode": mode, "scope": "reference_pipeline_only" if mode == "replay" else
               "frozen_corpus_retrieval" if mode == "retrieval" else "frozen_component_targets",
               "context_source": context_source, "cases": len(rows), "completed": sum(r["status"] == "completed" for r in rows),
               "failed": sum(r["status"] == "failed" for r in rows), "not_run": sum(r["status"] == "not_run" for r in rows),
               "rule_passed": sum(r["scores"].get("rule_passed", False) for r in rows),
               "rule_scored": sum("rule_passed" in r["scores"] for r in rows),
               "semantic_judged": sum("judge" in r for r in rows),
               "judge_errors": sum("judge_error" in r for r in rows),
               "human_review_pending": sum(r["status"] == "completed" for r in rows),
               "model_calls": sum(len((r["outcome"] or {}).get("model_events", [])) for r in rows),
               "target_tokens": sum((e.get("usage_metadata") or {}).get("total_tokens", 0)
                                    for r in rows for e in (r["outcome"] or {}).get("model_events", [])),
               "judge_tokens": sum((r.get("judge", {}).get("usage_metadata") or {}).get("total_tokens", 0) for r in rows),
               "metrics": {}, "run_config": run_config or {}, "git_commit": commit, "git_dirty": dirty, "python": platform.python_version(),
               "knowledge_snapshot": assets["manifest"]["knowledge_snapshot"],
               "asset_hashes": assets["manifest"]["asset_hashes"],
               "framework_sha256": {p.name: fingerprint(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
               "recorded_at": datetime.now(timezone.utc).isoformat()}
    summary["real_target_model_attempts"] = summary["model_calls"] if mode == "live" else 0
    summary["framework_sha256"]["evals/run_benchmark.py"] = fingerprint(ROOT / "evals/run_benchmark.py")
    # Report components separately: tool performance must not be averaged with RAG.
    for suite in ("rag", "tools"):
        suite_rows = [r for r in rows if r["suite"] == suite]
        summary["metrics"][suite] = {key: mean_present(suite_rows, key) for key in (
            "evidence_recall_at_k", "evidence_mrr", "claim_pattern_coverage", "tool_precision", "tool_recall", "tool_f1",
            "correctness", "faithfulness", "llm_judged_task_passed")}
    save(output / "summary.json", summary)
    return summary
