import pytest

from services.sql_executor import execute_sql, SqlQueryError
from utils.query_trace import QueryTrace


def run(sql, tmp_path, *, params=None, records=None, **limits):
    trace = QueryTrace(user_id="1001", thread_id="test", question="查询覆盖率", root=tmp_path)
    records = records if records is not None else [
        {"month": "2025-01", "coverage_pct": 85, "daily_clean_area_m2": 45,
         "main_brush_remaining_days": None, "hepa_remaining_pct": None},
        {"month": "2025-02", "coverage_pct": 86, "daily_clean_area_m2": None,
         "main_brush_remaining_days": None, "hepa_remaining_pct": None},
    ]
    return execute_sql(sql, params or {}, records, trace, **limits), trace


def test_parameterized_average(tmp_path):
    result, trace = run("SELECT AVG(coverage_pct) AS value FROM usage_monthly WHERE month <= :end", tmp_path, params={"end": "2025-02"})
    assert result.rows == [[85.5]]
    event = next(e for e in trace.events if e["event"] == "sql_execution_started")
    assert event["params"] == {"end": "2025-02"}
    assert ":end" in event["sql"]


def test_range_and_alternative_conditions_are_boolean_operators(tmp_path):
    result, _ = run("SELECT month, coverage_pct FROM usage_monthly "
                    "WHERE month >= :start AND month <= :end "
                    "AND (coverage_pct < :low OR coverage_pct > :high) ORDER BY month", tmp_path,
                    params={"start": "2025-01", "end": "2025-02", "low": 86, "high": 90})
    assert result.rows == [["2025-01", 85.0]]


@pytest.mark.parametrize("sql", [
    "DROP TABLE usage_monthly", "DELETE FROM usage_monthly", "PRAGMA query_only=OFF",
    "ATTACH DATABASE 'other.db' AS other", "SELECT * FROM sqlite_master",
    "SELECT * FROM main.usage_monthly", "SELECT * FROM users",
    "SELECT month FROM usage_monthly; SELECT month FROM usage_monthly",
    "SELECT load_extension('fake') FROM usage_monthly",
    "SELECT * FROM pragma_table_info('usage_monthly')",
    "SELECT * FROM usage_monthly UNION SELECT * FROM usage_monthly",
    "WITH x AS (SELECT * FROM usage_monthly) SELECT * FROM x",
])
def test_rejects_unsafe_queries_before_execution(sql, tmp_path):
    trace = QueryTrace(user_id="1001", thread_id="test", question="查询", root=tmp_path)
    with pytest.raises(SqlQueryError):
        execute_sql(sql, {}, [], trace)
    assert not any(e["event"] == "sql_execution_started" for e in trace.events)


def test_unknown_column_is_repairable(tmp_path):
    with pytest.raises(SqlQueryError) as result:
        run("SELECT temperature FROM usage_monthly", tmp_path)
    assert result.value.repairable


def test_missing_parameter_is_recorded(tmp_path):
    with pytest.raises(SqlQueryError):
        run("SELECT month FROM usage_monthly WHERE month=:month", tmp_path)
    assert any("sql_execution_failed" in p.read_text(encoding="utf-8") for p in tmp_path.rglob("*.jsonl"))


def test_result_truncation_is_explicit(tmp_path):
    result, _ = run("SELECT month FROM usage_monthly ORDER BY month", tmp_path, max_rows=1)
    assert result.rows == [["2025-01"]] and result.truncated


def test_instruction_budget_stops_cartesian_query(tmp_path):
    records = [{"month": "2025-01", "coverage_pct": 85, "daily_clean_area_m2": None,
                "main_brush_remaining_days": None, "hepa_remaining_pct": None}] * 100
    with pytest.raises(SqlQueryError):
        run("SELECT COUNT(*) AS count FROM usage_monthly a, usage_monthly b, usage_monthly c", tmp_path,
            records=records, instruction_budget=1000)


def test_parameter_content_is_never_executed_as_sql(tmp_path):
    result, _ = run("SELECT month FROM usage_monthly WHERE month=:month", tmp_path,
                    params={"month": "2025-01'; DROP TABLE usage_monthly;--"})
    assert result.rows == []
