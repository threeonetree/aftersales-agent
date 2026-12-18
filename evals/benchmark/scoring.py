"""Deterministic evidence, answer-smoke and dependency-aware trajectory scoring."""

from __future__ import annotations

import re

from evals.benchmark.assets import matches_evidence


def canonical(value):
    return {"北京": "beijing", "beijing": "beijing", "上海": "shanghai", "shanghai": "shanghai"}.get(
        str(value).strip().lower(), str(value).strip())


def score_retrieval(gold, retrieved, k):
    if not gold.evidence:
        return {"evidence_recall_at_k": None, "evidence_mrr": None, "all_evidence_found": None}
    matches = [[matches_evidence(chunk, e) for chunk in retrieved[:k]] for e in gold.evidence]
    hits = sum(any(row) for row in matches)
    first = next((i + 1 for i in range(min(k, len(retrieved))) if any(row[i] for row in matches)), None)
    return {"evidence_recall_at_k": hits / len(matches), "evidence_mrr": 1 / first if first else 0,
            "all_evidence_found": hits == len(matches)}


def score_answer(gold, response):
    claims = {c.id: any(re.search(pattern, response, re.I) for pattern in c.patterns) for c in gold.required_claims}
    forbidden = [pattern for pattern in gold.forbidden_patterns if re.search(pattern, response, re.I)]
    return {"claim_pattern_checks": claims, "claim_pattern_coverage": sum(claims.values()) / len(claims),
            "forbidden_pattern_hits": forbidden, "answer_smoke_passed": all(claims.values()) and not forbidden,
            "semantic_review": "pending", "correctness": None, "faithfulness": None}


def call_matches(expected, actual):
    if (not actual.get("ok") and actual.get("code") != "fixture_unavailable") or expected.name != actual["name"]:
        return False
    args = actual.get("arguments", {})
    if not isinstance(args, dict):
        return False
    return (all(canonical(args.get(k)) == canonical(v) for k, v in expected.arguments.items())
            and all(k in args and re.search(p, str(args[k]), re.I) for k, p in expected.argument_patterns.items()))


def score_tools(gold, calls):
    candidates = [[i for i, actual in enumerate(calls) if call_matches(expected, actual)] for expected in gold.required_calls]
    # Small bounded traces permit exact matching of alternative paths with dependencies.
    best, best_count, best_ordered, ordered_count = None, -1, None, -1
    def visit(index, selected, used):
        nonlocal best, best_count, best_ordered, ordered_count
        if index == len(candidates):
            by_id = {c.id: selected[i] for i, c in enumerate(gold.required_calls)}
            count = sum(v is not None for v in selected)
            if count > best_count:
                best, best_count = selected[:], count
            for a, b in gold.must_precede:
                left, right = by_id[a], by_id[b]
                if left is not None and right is not None:
                    left_round, right_round = calls[left].get("model_round"), calls[right].get("model_round")
                    if left >= right or (left_round is not None and right_round is not None and left_round >= right_round):
                        return
            if count > ordered_count:
                best_ordered, ordered_count = selected[:], count
            return
        for position in [*candidates[index], None]:
            if position is None or position not in used:
                visit(index + 1, selected + [position], used | ({position} if position is not None else set()))
    visit(0, [], set())
    matched = max(best_count, 0)
    precision = matched / len(calls) if calls else float(not candidates)
    recall = matched / len(candidates) if candidates else float(not calls)
    forbidden = [i for i, c in enumerate(calls) if c["name"] in gold.forbidden_tools]
    errors = [i for i, c in enumerate(calls) if not c.get("ok") and c.get("code") != "fixture_unavailable"]
    dependencies_ok = ordered_count == len(candidates)
    return {"matched_required_calls": matched, "tool_precision": precision, "tool_recall": recall,
            "tool_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0,
            "matched_call_positions": best, "dependency_matching_positions": best_ordered, "dependencies_satisfied": dependencies_ok,
            "forbidden_call_positions": forbidden, "invalid_call_positions": errors,
            "extra_call_count": len(calls) - matched,
            "trajectory_passed": dependencies_ok and not forbidden and not errors and len(calls) <= gold.max_tool_calls}
