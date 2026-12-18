"""Run reference-pipeline checks or real-model Text-to-SQL evaluation."""

from __future__ import annotations

import argparse
from datetime import date, datetime
import json
import math
from pathlib import Path

from services.sql_query_service import SqlQueryService, is_analytics_request
from services.user_data_service import UserDataService
from utils.model_errors import _exception_text
from utils.path_tool import get_abs_path


class ReferencePlanModel:
    """An explicit offline replay of annotated plans, for pipeline checks only."""
    model_name = "reference-plan-replay"
    extra_body = {}

    def __init__(self, plans):
        self.plans = iter(plans)

    def bind(self, **kwargs):
        return self

    def invoke(self, messages):
        from langchain_core.messages import AIMessage
        return AIMessage(content=json.dumps(next(self.plans), ensure_ascii=False))


def results_equal(expected, actual, ordered=True):
    if len(expected) != len(actual):
        return False
    if not ordered:
        expected, actual = sorted(expected, key=repr), sorted(actual, key=repr)
    for left, right in zip(expected, actual):
        if len(left) != len(right):
            return False
        for a, b in zip(left, right):
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                if not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6):
                    return False
            elif a != b:
                return False
    return True


def canonical_rows(outcome, turn):
    expected_plan = turn["reference_plan"]
    metric = expected_plan["metric"]
    columns = turn.get("expected_columns") or (["value"] if expected_plan["operation"] == "average" else ["month", metric])
    actual_columns = list(outcome.columns)
    if columns == ["value"] and metric in actual_columns:
        actual_columns[actual_columns.index(metric)] = "value"
    if not all(c in actual_columns for c in columns):
        return outcome.rows
    indexes = [actual_columns.index(c) for c in columns]
    return [[row[index] for index in indexes] for row in outcome.rows]


def evaluate_cases(cases, data, *, mode, output_dir, live_model=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    halted = False
    for case in cases:
        previous = None
        model = live_model if mode == "live" else ReferencePlanModel([t["reference_plan"] for t in case["turns"]])
        service = SqlQueryService(model, data, trace_root=output_dir / "traces", today=date.fromisoformat(case["today"]))
        for index, turn in enumerate(case["turns"]):
            row = {"case_id": case["id"], "turn": index + 1, "split": case["split"], "question": turn["question"],
                   "user_id": case["user_id"], "passed": False, "status": "not_run", "trace": None}
            if not halted:
                try:
                    row["route_eligible"] = is_analytics_request(turn["question"], previous)
                    outcome = service.execute(turn["question"], case["user_id"], case["id"], previous)
                    previous = outcome.plan
                    row.update(status=outcome.status, response=outcome.response, columns=outcome.columns,
                               rows=outcome.rows, plan=outcome.plan, trace=outcome.trace)
                    row["passed"] = row["route_eligible"] and outcome.status == turn["expected_status"]
                    if "expected_columns" in turn:
                        row["columns_correct"] = all(c in outcome.columns for c in turn["expected_columns"])
                        row["passed"] &= row["columns_correct"]
                    if "expected_period" in turn:
                        actual_period = [outcome.plan.get(key) for key in ("start_month", "end_month")] if outcome.plan else None
                        row["period_correct"] = actual_period == turn["expected_period"]
                        row["passed"] &= row["period_correct"]
                    if turn["expected_rows"] is not None:
                        row["passed"] &= results_equal(turn["expected_rows"], canonical_rows(outcome, turn), turn["ordered"])
                    response_checks = {text: text in outcome.response for text in turn.get("response_must_contain", [])}
                    response_checks.update({f"exclude:{text}": text not in outcome.response
                                            for text in turn.get("response_must_not_contain", [])})
                    row["response_checks"] = response_checks
                    row["passed"] &= all(response_checks.values())
                except Exception as error:
                    row.update(status="failed", error_type=type(error).__name__, trace_id=getattr(error, "trace_id", None))
                    if row["trace_id"]:
                        from scripts.inspect_query_trace import find_trace
                        try:
                            evidence = find_trace(row["trace_id"], output_dir / "traces")
                            row["trace"] = {"trace_id": row["trace_id"], **evidence}
                        except (OSError, ValueError):
                            row["trace_missing"] = True
                    halted = any(code in _exception_text(error).lower() for code in (
                        "freetieronly", "arrearage", "invalidapikey", "unauthorized", "authenticationerror"))
            rows.append(row)
            # Persist completed rows immediately, including a provider-terminal failure.
            (output_dir / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    traces = [r["trace"] for r in rows if r["trace"]]
    summary = {
        "mode": mode,
        "evaluation_scope": "live_model_sql_service" if mode == "live" else "reference_plan_pipeline_only",
        "model": getattr(live_model, "model_name", None) if mode == "live" else "reference-plan-replay",
        "turns": len(rows), "passed": sum(r["passed"] for r in rows),
        "accuracy": sum(r["passed"] for r in rows) / len(rows) if rows else 0,
        "not_run": sum(r["status"] == "not_run" for r in rows),
        "trace_expected": sum(r["status"] != "not_run" for r in rows),
        "trace_complete": sum(bool(t["events"] and t["events"][-1]["event"] == "request_finished") for t in traces),
        "model_calls": sum(e["event"] == "model_started" for t in traces for e in t["events"]),
        "tokens": sum((e.get("usage_metadata") or {}).get("total_tokens", 0) for t in traces for e in t["events"]),
        "elapsed_ms": sum(t["events"][-1].get("elapsed_ms", 0) for t in traces),
        "data_fingerprint": data.monthly_rows(cases[0]["user_id"])[1]["fingerprint"] if cases else None,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["reference", "live"], default="reference")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    parser.add_argument("--cases", type=Path, default=Path(get_abs_path("evals/sql/cases.json")))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.cases.read_text(encoding="utf-8"))
    cases = [c for c in payload["cases"] if args.split == "all" or c["split"] == args.split]
    data = UserDataService(get_abs_path("data/external/users.json"), get_abs_path("data/external/records.csv"), get_abs_path("data/runtime/usage.sqlite3"))
    model = None
    if args.mode == "live":
        from model.factory import chat_model
        model = chat_model
    output = args.output or Path(get_abs_path("evals/results")) / f"sql_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{args.mode}"
    summary = evaluate_cases(cases, data, mode=args.mode, output_dir=output, live_model=model)
    print(json.dumps({**summary, "output": str(output)}, ensure_ascii=False, indent=2))
    return 0 if summary["passed"] == summary["turns"] and summary["turns"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
