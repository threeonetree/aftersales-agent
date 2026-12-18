"""The benchmark must isolate labels, enforce fixtures and preserve failures offline."""

from copy import deepcopy
import json
from pathlib import Path
import shutil

from langchain_core.messages import AIMessage
import pytest

from evals.benchmark.assets import ASSETS, ROOT, fingerprint, load_assets, load_dataset
from evals.benchmark.retrieval import FrozenRetriever
from evals.benchmark.runner import ReplayModel, evaluate
from evals.benchmark.schema import Dataset
from evals.benchmark.scoring import score_answer, score_retrieval, score_tools
from evals.benchmark.targets import BudgetExceeded, FixtureTools, run_tool_target


@pytest.fixture
def assets():
    return load_assets()


@pytest.fixture
def cases(assets):
    return {c.id: c for name in ("rag_cases.json", "tool_cases.json")
            for c in load_dataset(ASSETS.parent / name, assets).cases}


def call(name, args=None, id="call-1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args or {}, "id": id, "type": "tool_call"}])


class RecordingModel:
    model_name = "offline-scripted-model"
    def __init__(self, responses):
        self.responses = iter(responses)
        self.seen = []
        self.registered = []
        self.bound_options = []

    def bind_tools(self, tools):
        self.registered = deepcopy(tools)
        return self

    def bind(self, **kwargs):
        self.bound_options.append(kwargs)
        return self

    def invoke(self, messages):
        self.seen.append(deepcopy(messages))
        value = next(self.responses)
        if isinstance(value, Exception):
            raise value
        return value


def test_pilot_has_twenty_development_cases_with_verified_gold(assets, cases):
    assert len(cases) == 20 and len(assets["chunks"]) == 143
    assert len(assets["registry"]["tools"]) == 6
    assert {c.split for c in cases.values()} == {"dev"}
    assert {c.review_status for c in cases.values()} == {"pending"}
    assert all(score_answer(c.gold, c.gold.reference_answer)["answer_smoke_passed"] for c in cases.values())


def test_hashes_ignore_checkout_line_endings_but_not_semantic_changes(tmp_path):
    path = tmp_path / "file.txt"
    path.write_bytes(b"alpha\nbeta\n")
    before = fingerprint(path)
    path.write_bytes(b"alpha\r\nbeta\r\n")
    assert fingerprint(path) == before
    path.write_bytes(b"gamma\r\nbeta\r\n")
    assert fingerprint(path) != before


def test_asset_tampering_is_rejected_before_any_model_use(tmp_path):
    destination = tmp_path / "assets"
    shutil.copytree(ASSETS, destination)
    (destination / "fixtures.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_assets(destination)


def test_source_drift_is_rejected(tmp_path):
    destination = tmp_path / "assets"
    shutil.copytree(ASSETS, destination)
    path = destination / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["source_hashes"]["prompts/main_prompt.txt"] = "wrong"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Source drift"):
        load_assets(destination)


def test_paraphrase_groups_cannot_leak_across_splits(cases):
    first = cases["rag-brush-hair"].model_dump(mode="json")
    second = deepcopy(first)
    second.update(id="held-out-paraphrase", split="test")
    with pytest.raises(ValueError, match="cross dev/test"):
        Dataset(version="test", purpose="test", cases=[first, second])


def test_missing_source_evidence_cannot_be_silently_accepted(tmp_path, assets, cases):
    case = cases["rag-brush-hair"].model_dump(mode="json")
    case["gold"]["evidence"][0]["quote"] = "This is not a real knowledge source quote"
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"version": "test", "purpose": "test", "cases": [case]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unverified source evidence"):
        load_dataset(path, assets)


def test_alternative_evidence_and_duplicate_chunks_are_scored_by_fact(cases):
    gold = cases["rag-charge-contacts"].gold.model_copy(deep=True)
    from evals.benchmark.schema import EvidenceSpan
    gold.evidence[0].alternatives = [EvidenceSpan(source="alternate.txt", quote="用干布清理充电金属触点")]
    chunk = {"source": "alternate.txt", "text": "说明：用干布清理充电金属触点。"}
    scores = score_retrieval(gold, [chunk, chunk], 3)
    assert scores["evidence_recall_at_k"] == 1 and scores["evidence_mrr"] == 1


def test_multiple_evidence_units_must_all_be_found(cases):
    gold = cases["rag-brush-hair"].gold
    scores = score_retrieval(gold, [{"source": "data/维护保养.txt", "text": gold.evidence[0].quote}], 3)
    assert scores["evidence_recall_at_k"] == 0.5 and not scores["all_evidence_found"]
    assert score_retrieval(cases["rag-unknown-e99"].gold, [], 3)["evidence_recall_at_k"] is None


def test_fixture_does_not_give_correct_weather_for_wrong_city(assets, cases):
    case = cases["tool-weather-explicit"]
    tools = FixtureTools(assets["registry"], assets["fixtures"][case.environment.fixture_id], case.input)
    response = tools.call("get_weather", {"city": "Shanghai"})
    assert not response["available"] and "temperature_c" not in response
    assert not score_tools(case.gold, tools.calls)["trajectory_passed"]


@pytest.mark.parametrize("name,arguments,code", [
    ("fake_tool", {}, "unknown_tool"), ("get_weather", {"city": 12}, "invalid_arguments"),
    ("get_weather", {"city": "Beijing", "extra": "x"}, "invalid_arguments"),
    ("fetch_external_data", {"user_id": "1002", "month": "2025-12"}, "permission_denied"),
    ("fetch_external_data", {"user_id": "1001", "month": "2025-11"}, "permission_denied"),
])
def test_tool_gateway_rejects_unsupported_or_unauthorized_calls(assets, cases, name, arguments, code):
    case = cases["tool-report-december"]
    tools = FixtureTools(assets["registry"], assets["fixtures"][case.environment.fixture_id], case.input, "2025-12")
    tools.call(name, arguments)
    assert tools.calls[-1]["code"] == code


def test_dependency_order_is_enforced_but_independent_order_is_allowed(cases):
    gold = cases["tool-weather-location"].gold
    calls = [{"name": "get_weather", "arguments": {"city": "北京"}, "ok": True},
             {"name": "get_user_location", "arguments": {}, "ok": True}]
    reversed_scores = score_tools(gold, calls)
    assert not reversed_scores["trajectory_passed"] and reversed_scores["tool_f1"] == 1
    independent = gold.model_copy(update={"must_precede": []})
    assert score_tools(independent, calls)["trajectory_passed"]


def test_dependent_calls_in_same_model_response_are_not_causally_ordered(assets, cases):
    case = cases["tool-weather-location"]
    message = AIMessage(content="", tool_calls=[
        {"name": "get_user_location", "args": {}, "id": "location", "type": "tool_call"},
        {"name": "get_weather", "args": {"city": "Beijing"}, "id": "weather", "type": "tool_call"}])
    model = RecordingModel([message, AIMessage(content="北京当前12℃。")])
    outcome = run_tool_target(case.input, case.environment, assets["registry"], assets["fixtures"][case.environment.fixture_id], model)
    assert [c["model_round"] for c in outcome["calls"]] == [1, 1]
    scores = score_tools(case.gold, outcome["calls"])
    assert scores["tool_f1"] == 1 and not scores["dependencies_satisfied"]
    assert not scores["trajectory_passed"]


def test_repeated_one_call_cannot_satisfy_two_required_calls(cases):
    gold = cases["tool-location"].gold.model_copy(deep=True)
    duplicate = gold.required_calls[0].model_copy(update={"id": "second"})
    gold.required_calls.append(duplicate)
    scores = score_tools(gold, [{"name": "get_user_location", "arguments": {}, "ok": True}])
    assert scores["matched_required_calls"] == 1 and not scores["trajectory_passed"]


def test_target_never_sees_gold_and_fixture_is_visible_only_after_call(tmp_path, assets, cases):
    case = cases["tool-weather-location"].model_copy(deep=True)
    case.gold.reference_answer = "GOLD_CANARY_DO_NOT_SEND"
    model = RecordingModel([call("get_user_location"), call("get_weather", {"city": "Beijing"}, "call-2"),
                            AIMessage(content="按用户资料中的北京查询，当前12℃。")])
    summary = evaluate([case], assets, None, tmp_path / "results", mode="live", model=model)
    encoded = json.dumps([[m.content for m in messages] for messages in model.seen], ensure_ascii=False)
    assert "GOLD_CANARY_DO_NOT_SEND" not in encoded
    assert "required_calls" not in encoded and "must_precede" not in encoded
    assert "temperature_c" not in str([m.content for m in model.seen[0]])
    assert "temperature_c" not in str([m.content for m in model.seen[1]])
    assert "temperature_c" in str([m.content for m in model.seen[2]])
    assert len(model.registered) == 6 and summary["rule_passed"] == 1
    assert summary["metrics"]["tools"]["correctness"]["value"] is None


def test_rag_generator_and_judge_have_separate_label_visibility(tmp_path, assets, cases):
    case = cases["rag-charge-contacts"].model_copy(deep=True)
    case.gold.reference_answer += " GOLD_JUDGE_ONLY"
    retriever = FrozenRetriever(assets["chunks"])
    target = RecordingModel([AIMessage(content="用干布擦拭充电触点。")])
    judge = RecordingModel([AIMessage(content=json.dumps({"correctness": True, "faithfulness": True, "explanation": "依据充分"}))])
    summary = evaluate([case], assets, retriever, tmp_path / "results", mode="live", model=target, judge_model=judge)
    assert "GOLD_JUDGE_ONLY" not in target.seen[0][0].content
    assert "GOLD_JUDGE_ONLY" in judge.seen[0][1].content
    assert summary["semantic_judged"] == 1


def test_budget_failure_retains_calls_and_model_attempts(assets, cases):
    case = cases["tool-location"]
    model = RecordingModel([call("get_user_location"), call("get_user_location", id="again")])
    with pytest.raises(BudgetExceeded) as caught:
        run_tool_target(case.input, case.environment, assets["registry"], assets["fixtures"][case.environment.fixture_id],
                        model, max_model_calls=2)
    assert len(caught.value.evaluation_evidence["calls"]) == 1
    assert len(caught.value.evaluation_evidence["model_events"]) == 2
    assert model.bound_options[-1] == {"tool_choice": "none"}
    assert caught.value.evaluation_evidence["model_events"][-1]["request_policy"]["final_answer_only"]
    # The provider's extra request remains in model_events but is not executed.
    assert caught.value.evaluation_evidence["model_events"][-1]["tool_calls"][0]["id"] == "again"


def test_report_reserves_its_fourth_request_for_final_answer(assets, cases):
    case = cases["tool-report-december"]
    model = RecordingModel([call("get_user_id"), call("fill_context_for_report", id="context"),
                            call("fetch_external_data", {"user_id": "1001", "month": "2025-12"}, "record"),
                            AIMessage(content="2025年12月：覆盖率90%，日均清扫50㎡，主刷剩余30天，HEPA滤网剩余10%。")])
    outcome = run_tool_target(case.input, case.environment, assets["registry"],
                              assets["fixtures"][case.environment.fixture_id], model)
    assert len(outcome["model_events"]) == 4 and len(outcome["calls"]) == 3
    assert model.bound_options == [{"tool_choice": "none"}]
    assert [e["request_policy"]["remaining_model_calls"] for e in outcome["model_events"]] == [4, 3, 2, 1]
    assert score_tools(case.gold, outcome["calls"])["trajectory_passed"]
    assert score_answer(case.gold, outcome["response"])["answer_smoke_passed"]
    assert '"found": true' in model.seen[-1][-1].content


def test_optional_knowledge_failure_keeps_queried_report_data(assets, cases):
    case = cases["tool-report-december"]
    fixture = deepcopy(assets["fixtures"][case.environment.fixture_id])
    fixture["responses"][0].update(code="fixture_unavailable", response={"available": False, "error": "Knowledge unavailable"})
    model = RecordingModel([call("get_user_id"), call("fill_context_for_report", id="context"),
                            call("fetch_external_data", {"user_id": "1001", "month": "2025-12"}, "record"),
                            call("rag_summarize", {"query": "HEPA滤网剩余10%更换建议 主刷剩余30天保养"}, "knowledge"),
                            AIMessage(content="2025年12月：覆盖率90%，日均清扫50㎡，主刷剩余30天，HEPA滤网剩余10%。保养建议暂无法补充。")])
    outcome = run_tool_target(case.input, case.environment, assets["registry"], fixture, model, max_model_calls=5)
    assert len(outcome["model_events"]) == 5 and outcome["calls"][-1]["code"] == "fixture_unavailable"
    assert model.bound_options[-1] == {"tool_choice": "none"}
    assert score_answer(case.gold, outcome["response"])["answer_smoke_passed"]
    assert any('"found": true' in str(m.content) for m in model.seen[-1])
    assert "Knowledge unavailable" in model.seen[-1][-1].content


def test_exhausted_tool_budget_still_allows_final_answer(assets, cases):
    case = cases["tool-weather-explicit"]
    model = RecordingModel([call("get_weather", {"city": "Beijing"}), AIMessage(content="北京气温12℃。")])
    outcome = run_tool_target(case.input, case.environment, assets["registry"],
                              assets["fixtures"][case.environment.fixture_id], model, max_tool_calls=1)
    assert len(outcome["model_events"]) == 2 and len(outcome["calls"]) == 1
    assert outcome["model_events"][-1]["request_policy"]["remaining_tool_calls"] == 0
    assert model.bound_options[-1] == {"tool_choice": "none"}


def test_report_fixture_covers_maintenance_but_not_arbitrary_queries(assets, cases):
    case = cases["tool-report-december"]
    tools = FixtureTools(assets["registry"], assets["fixtures"][case.environment.fixture_id], case.input, "2025-12")
    result = tools.call("rag_summarize", {"query": "HEPA滤网剩余10%更换建议 主刷剩余30天保养"})
    assert tools.calls[-1]["ok"] and "断开电源" in result
    assert "unmatched_fixture" not in str(result)
    tools.call("rag_summarize", {"query": "北京天气如何"})
    assert tools.calls[-1]["code"] == "unmatched_fixture"


def test_terminal_provider_failure_preserves_trace_and_unrun_denominator(tmp_path, assets, cases):
    chosen = [cases["tool-location"], cases["tool-thanks"]]
    model = RecordingModel([RuntimeError("InvalidApiKey sk-privatevalue")])
    summary = evaluate(chosen, assets, None, tmp_path / "results", mode="live", model=model)
    rows = json.loads((tmp_path / "results/results.json").read_text(encoding="utf-8"))
    assert summary["cases"] == 2 and summary["failed"] == 1 and summary["not_run"] == 1
    assert summary["real_target_model_attempts"] == 1
    assert rows[0]["outcome"]["model_events"][0]["status"] == "failed"
    assert "sk-privatevalue" not in (tmp_path / "results/results.json").read_text(encoding="utf-8")


def test_full_tool_reference_pipeline_is_not_reported_as_real_model_accuracy(tmp_path, assets, cases):
    chosen = [c for c in cases.values() if c.suite == "tools"]
    summary = evaluate(chosen, assets, None, tmp_path / "results", mode="replay")
    assert summary["completed"] == summary["rule_passed"] == 10
    assert summary["scope"] == "reference_pipeline_only" and summary["real_target_model_attempts"] == 0
    assert summary["semantic_judged"] == 0


def test_default_cli_only_validates_without_loading_live_clients(monkeypatch, capsys):
    from evals.run_benchmark import main
    import sys
    monkeypatch.setattr(sys, "argv", ["benchmark"])
    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["validated_cases"] == 20 and result["model_calls"] == 0


def test_cli_can_select_only_four_affected_cases_without_model_calls(monkeypatch, capsys):
    from evals.run_benchmark import main
    import sys
    monkeypatch.setattr(sys, "argv", ["benchmark", "--suite", "tools", "--case-id", "tool-location",
                                      "tool-weather-location", "tool-report-december", "tool-unknown-code"])
    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["validated_cases"] == 4 and result["model_calls"] == 0


def test_cli_rejects_unknown_case_id_before_model_setup(monkeypatch):
    from evals.run_benchmark import main
    from evals.benchmark import live_model
    import sys
    monkeypatch.setattr(live_model, "chat_client", lambda *_: pytest.fail("Unknown case must not reach API setup"))
    monkeypatch.setattr(sys, "argv", ["benchmark", "--mode", "live", "--case-id", "typo-case"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


def test_oracle_generator_diagnosis_never_reports_retrieval_scores(tmp_path, assets, cases):
    case = cases["rag-charge-contacts"]
    model = RecordingModel([AIMessage(content="用干布擦拭充电触点。")])
    summary = evaluate([case], assets, None, tmp_path / "results", mode="live", context_source="oracle", model=model)
    assert summary["metrics"]["rag"]["evidence_recall_at_k"]["n"] == 0
    assert "干布擦拭" in model.seen[0][0].content


def test_failed_judge_keeps_target_result_and_marks_scoring_incomplete(tmp_path, assets, cases):
    case = cases["tool-thanks"]
    model = RecordingModel([AIMessage(content="不客气。")])
    judge = RecordingModel([RuntimeError("provider judge unavailable")])
    summary = evaluate([case], assets, None, tmp_path / "results", mode="live", model=model, judge_model=judge)
    row = json.loads((tmp_path / "results/results.json").read_text(encoding="utf-8"))[0]
    assert summary["completed"] == 1 and summary["judge_errors"] == 1
    assert row["outcome"]["response"] == "不客气。" and row["scores"]["correctness"] is None


def test_case_ids_cannot_escape_trace_directory(cases):
    from evals.benchmark.schema import Case
    data = cases["tool-thanks"].model_dump(mode="json")
    data["id"] = "../outside"
    with pytest.raises(ValueError):
        Case.model_validate(data)


def test_cli_detects_cross_file_group_leakage(tmp_path, monkeypatch, cases):
    from evals.run_benchmark import main
    import sys
    paths = []
    for index, split in enumerate(("dev", "test")):
        data = cases["tool-thanks"].model_dump(mode="json")
        data.update(id=f"case-{index}", split=split)
        path = tmp_path / f"cases-{index}.json"
        path.write_text(json.dumps({"version": "test", "purpose": "test", "cases": [data]}), encoding="utf-8")
        paths.append(str(path))
    monkeypatch.setattr(sys, "argv", ["benchmark", "--cases", *paths])
    with pytest.raises(ValueError, match="cross dev/test"):
        main()


def test_live_setup_failure_reports_all_cases_unrun(tmp_path, monkeypatch, capsys):
    from evals.run_benchmark import main
    from evals.benchmark import live_model
    import sys
    def no_key(*_args, **_kwargs):
        raise RuntimeError("DASHSCOPE_API_KEY missing")
    monkeypatch.setattr(live_model, "chat_client", no_key)
    monkeypatch.setattr(sys, "argv", ["benchmark", "--mode", "live", "--output", str(tmp_path / "results")])
    assert main() == 2
    result = json.loads(capsys.readouterr().out)
    assert result["not_run"] == result["cases"] == 20
    assert result["completed"] == result["real_target_model_attempts"] == 0


def test_fixture_arguments_cannot_be_wildcards_for_wrong_inputs(tmp_path):
    destination = tmp_path / "assets"
    shutil.copytree(ASSETS, destination)
    path = destination / "fixtures.json"
    fixture_data = json.loads(path.read_text(encoding="utf-8"))
    fixture_data["weather-ok"]["responses"][0]["arguments"] = {}
    path.write_text(json.dumps(fixture_data), encoding="utf-8")
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["asset_hashes"]["fixtures.json"] = fingerprint(path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="match every required"):
        load_assets(destination)


@pytest.mark.parametrize("strategy", ["vector", "hybrid"])
def test_optional_vector_retrieval_batches_and_cleans_its_own_index(assets, monkeypatch, strategy):
    import sys
    from types import SimpleNamespace
    class FakeChroma:
        def __init__(self, **kwargs):
            self.documents = []
            self.deleted = False
        def add_documents(self, documents, ids):
            assert len(documents) <= 20 and len(documents) == len(ids)
            self.documents.extend(documents)
        def similarity_search(self, question, k):
            return self.documents[:k]
        def delete_collection(self):
            self.deleted = True
    monkeypatch.setitem(sys.modules, "langchain_chroma", SimpleNamespace(Chroma=FakeChroma))
    retriever = FrozenRetriever(assets["chunks"][:45], strategy=strategy, embedding=object())
    index = retriever.vector
    assert len(index.documents) == 45
    assert len(retriever.retrieve("如何清理主刷")) == 3
    retriever.close()
    assert index.deleted
