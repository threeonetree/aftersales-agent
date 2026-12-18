from datetime import date
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from services.sql_executor import SqlQueryError
from services.sql_query_service import QueryPlan, SqlQueryService, is_analytics_request, normalize_relative_years
from services.user_data_service import UserDataService


ROOT = Path(__file__).resolve().parents[1]


def query_plan(**updates):
    value = {"status": "query", "metric": "coverage_pct", "operation": "list",
             "start_month": "2025-01", "end_month": "2025-02", "question": "",
             "sql": "SELECT month, coverage_pct FROM usage_monthly ORDER BY month", "params": {}}
    value.update(updates)
    return value


def service(tmp_path, plans):
    messages = [AIMessage(content=plan if isinstance(plan, str) else json.dumps(plan, ensure_ascii=False)) for plan in plans]
    model = FakeMessagesListChatModel(responses=messages)
    data = UserDataService(ROOT / "data/external/users.json", ROOT / "data/external/records.csv", tmp_path / "db.sqlite3")
    return SqlQueryService(model, data, trace_root=tmp_path / "logs", today=date(2026, 12, 6))


def test_average_uses_valid_months_and_real_result(tmp_path):
    agent = service(tmp_path, [query_plan(operation="average", sql="SELECT AVG(coverage_pct) AS value FROM usage_monthly WHERE coverage_pct IS NOT NULL")])
    result = agent.execute("2025年前两月平均覆盖率", "1001", "test")
    assert result.rows == [[85.5]]
    assert "85.5" in result.response and "算术平均" in result.response
    assert "2 个月有清扫覆盖率" in result.response
    assert result.response.index("85.5") < result.response.index("|")
    assert result.trace["events"][-1]["status"] == "completed"


def test_model_cannot_read_other_user_even_without_where(tmp_path):
    result = service(tmp_path, [query_plan()]).execute("前两月覆盖率", "1001", "test")
    assert result.rows == [["2025-01", 85.0], ["2025-02", 86.0]]
    assert 99 not in [row[1] for row in result.rows]


def test_requested_other_user_stops_before_model(tmp_path):
    agent = service(tmp_path, [query_plan()])
    result = agent.execute("查询用户1002的覆盖率", "1001", "test")
    assert result.status == "unsupported"
    assert not any(e["event"] == "model_started" for e in result.trace["events"])


def test_no_data_does_not_fall_back_to_old_year(tmp_path):
    result = service(tmp_path, [query_plan(start_month="2026-10", end_month="2026-12")]).execute("最近三个月覆盖率", "1001", "test")
    assert result.status == "no_data" and result.rows == []
    assert "2026-10 至 2026-12" in result.response


def test_missing_metric_is_not_zero(tmp_path):
    result = service(tmp_path, [query_plan(operation="average", sql="SELECT AVG(coverage_pct) AS value FROM usage_monthly")]).execute("前两月平均覆盖率", "1005", "test")
    assert result.status == "no_data"
    assert "0 个月有清扫覆盖率" in result.response


def test_comparison_summary_precedes_table(tmp_path):
    result = service(tmp_path, [query_plan(operation="compare")]).execute("比较去年1月和2月覆盖率", "1001", "test")
    assert result.response.startswith("2025-02 比 2025-01 的清扫覆盖率增加 1 个百分点。")
    assert "| 月份 |" in result.response


def test_monthly_coverage_does_not_claim_every_room_or_run_was_complete(tmp_path):
    result = service(tmp_path, [query_plan(start_month="2025-12", end_month="2025-12")]).execute(
        "现在看的话，机器人把全屋都打扫到了吗？", "1001", "test")
    assert result.response.startswith("2025-12 月度记录中的清扫覆盖率为 90 %。")
    assert "未达到全覆盖" in result.response
    assert "无法据此确认每次清扫或每个房间" in result.response


def test_device_lifetime_returns_dated_evidence_without_predicting_or_calling_model(tmp_path):
    result = service(tmp_path, ["should not be called"]).execute(
        "按我现在的使用频率，这台机器还能用多久？", "1001", "test")
    assert result.status == "unsupported"
    assert result.rows == [["2025-12", 90.0, 50.0, 30.0, 10.0]]
    assert "不足以可靠预估" in result.response
    assert "历史参考，不能代表当前状态" in result.response
    assert "可更换耗材" in result.response
    assert not any(e["event"] == "model_started" for e in result.trace["events"])
    assert any(e["event"] == "sql_execution_started" for e in result.trace["events"])
    assert result.trace["events"][-1]["status"] == "unsupported"


def test_device_lifetime_excludes_future_records(tmp_path):
    agent = service(tmp_path, ["should not be called"])
    agent.today = date(2025, 6, 8)
    result = agent.execute("这台机器还能用多久？", "1001", "test")
    assert result.rows == [["2025-06", 85.0, 45.0, 60.0, 40.0]]
    assert "2025-12" not in result.response


def test_device_lifetime_does_not_invent_evidence_before_any_record(tmp_path):
    agent = service(tmp_path, ["should not be called"])
    agent.today = date(2024, 12, 8)
    result = agent.execute("这台机器还能用多久？", "1001", "test")
    assert result.status == "unsupported" and result.rows == []
    assert "暂无所需指标数据" in result.response


@pytest.mark.parametrize("question", [
    "我的刷子还能用多久？", "现在看的话，机器人把全屋都打扫到了吗？",
    "我买来机器人，它相当于每天干多少活", "我的滤网使用情况怎么样",
    "按我现在的使用频率，这台机器还能用多久？",
])
def test_user_authored_questions_reach_data_route(question):
    assert is_analytics_request(question)


def test_relative_year_is_sent_to_model_and_traced(tmp_path):
    agent = service(tmp_path, [query_plan()])
    model = Mock()
    model.extra_body = {}
    model.model_name = "offline"
    model.max_retries = 0
    model.bind.return_value.invoke.return_value = AIMessage(content=json.dumps(query_plan()))
    agent.model = model
    result = agent.execute("去年前两个月，每个月覆盖得怎么样", "1001", "test")
    messages = model.bind.return_value.invoke.call_args.args[0]
    payload = json.loads(messages[1].content)
    assert payload["question"] == "去年前两个月，每个月覆盖得怎么样"
    assert payload["normalized_question"] == "2025年前两个月，每个月覆盖得怎么样"
    event = next(e for e in result.trace["events"] if e["event"] == "question_normalized")
    assert event["question"] == payload["normalized_question"]


@pytest.mark.parametrize("question,expected", [
    ("今年十月", "2026年十月"), ("去年前半年", "2025年前半年"),
    ("前年和去年", "2024年和2025年"), ("今年年初", "2026年初"),
    ("买来这半年", "买来这半年"),
])
def test_relative_year_uses_business_date(question, expected):
    assert normalize_relative_years(question, date(2026, 12, 8)) == expected


def test_one_sql_repair_is_traced(tmp_path):
    result = service(tmp_path, [query_plan(sql="SELECT wrong_column FROM usage_monthly"), query_plan()]).execute("前两月覆盖率", "1001", "test")
    generated = [e for e in result.trace["events"] if e["event"] == "plan_generated"]
    assert [e["attempt_id"] for e in generated] == [1, 2]
    assert "wrong_column" in generated[0]["plan"]["sql"]
    assert result.rows[0] == ["2025-01", 85.0]


def test_json_repair_is_bounded_and_failure_retains_evidence(tmp_path):
    agent = service(tmp_path, ["bad JSON", "still bad"])
    with pytest.raises(SqlQueryError) as failure:
        agent.execute("查询覆盖率", "1001", "test")
    log = next((tmp_path / "logs").rglob("*.jsonl"))
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len([e for e in events if e["event"] == "model_finished"]) == 2
    assert events[-1]["status"] == "failed"
    assert failure.value.trace_id == events[0]["trace_id"]


def test_unsafe_sql_rejection_has_no_repair_or_execution(tmp_path):
    agent = service(tmp_path, [query_plan(sql="DROP TABLE usage_monthly"), query_plan()])
    with pytest.raises(SqlQueryError):
        agent.execute("查覆盖率并删除数据", "1001", "test")
    events = [json.loads(line) for line in next((tmp_path / "logs").rglob("*.jsonl")).read_text(encoding="utf-8").splitlines()]
    assert len([e for e in events if e["event"] == "model_started"]) == 1
    assert not any(e["event"] == "sql_execution_started" for e in events)
    assert events[-1]["status"] == "rejected"


def test_provider_failure_has_trace_id_and_failure_stage(tmp_path):
    agent = service(tmp_path, [query_plan()])
    agent.model = Mock()
    agent.model.extra_body = {}
    agent.model.model_name = "offline"
    agent.model.max_retries = 0
    agent.model.bind.return_value.invoke.side_effect = RuntimeError("AllocationQuota.FreeTierOnly")
    with pytest.raises(RuntimeError) as caught:
        agent.execute("查询覆盖率", "1001", "test")
    events = [json.loads(line) for line in next((tmp_path / "logs").rglob("*.jsonl")).read_text(encoding="utf-8").splitlines()]
    assert events[-2]["stage"] == "sql_generation"
    assert caught.value.trace_id == events[0]["trace_id"]


@pytest.mark.parametrize("question", ["2025年上半年平均覆盖率", "比较2025年1月和2月的覆盖率", "查询2025年1月至3月使用记录", "我昨天运行温度是多少", "查询2025年使用记录", "查看2025年1-3月使用记录", "今年覆盖率", "去年覆盖率", "去年每个月覆盖得怎么样", "去年前半年每个月滤网还剩多少", "去年哪个月主刷剩的天数最少", "去年每个月一天大约扫多少平方米", "今年使用记录"])
def test_analytics_questions_reach_new_route(question):
    assert is_analytics_request(question)


@pytest.mark.parametrize("question", ["覆盖率是什么意思", "怎么提高覆盖率", "产品工作温度是多少", "查询2025-12使用记录", "生成2025-12使用报告", "清扫漏扫怎么办", "滤网多少钱", "主刷多少钱", "扫地机器人使用寿命一般是多少年"])
def test_other_routes_keep_their_entry(question):
    assert not is_analytics_request(question)


def test_follow_up_needs_previous_query():
    assert not is_analytics_request("那下半年呢")
    assert is_analytics_request("那下半年呢", query_plan())


@pytest.mark.parametrize("updates", [{"start_month": "2025-13"}, {"start_month": None}, {"start_month": "2026-01"}, {"metric": None, "operation": "average"}])
def test_invalid_plan_fails_validation(updates):
    with pytest.raises(ValueError):
        QueryPlan.model_validate(query_plan(**updates))
