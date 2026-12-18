import json
from unittest.mock import Mock

import pytest

from utils.app_errors import record_app_error
from utils.query_trace import QueryTrace, QueryTraceError


def test_error_id_locates_partial_trace_and_support_log(tmp_path, monkeypatch):
    logger = Mock()
    monkeypatch.setattr("utils.app_errors.get_logger", lambda name: logger)
    trace = QueryTrace(user_id="1001", thread_id="test", question="平均覆盖率", root=tmp_path)
    trace.emit("sql_generated", sql="SELECT broken FROM usage_monthly", params={})
    try:
        raise ValueError("unknown column")
    except ValueError as error:
        error.trace_id = trace.trace_id
        trace.fail("sql_validation", error)
        message = record_app_error(error)
    assert trace.error_id in message
    assert trace.trace_id in str(logger.error.call_args)
    events = [json.loads(line) for line in trace.path.read_text(encoding="utf-8").splitlines()]
    assert [e["sequence"] for e in events] == list(range(1, 5))
    assert events[1]["sql"] == "SELECT broken FROM usage_monthly"
    assert events[-1]["status"] == "failed"


def test_secrets_and_images_redacted_in_every_field(tmp_path, monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "secret-test-value")
    trace = QueryTrace(user_id="1001", thread_id="test", question="联系 13800138000 a@example.com", root=tmp_path)
    trace.emit("sql_generated", sql="SELECT 'secret-test-value'", params={"api_key": "secret-test-value", "x": "data:image/png;base64,QUJDRA=="})
    text = trace.path.read_text(encoding="utf-8")
    for secret in ["secret-test-value", "QUJDRA==", "13800138000", "a@example.com"]:
        assert secret not in text


def test_unwritable_trace_fails_explicitly(tmp_path):
    root = tmp_path / "file"
    root.write_text("not a directory")
    with pytest.raises(QueryTraceError) as caught:
        QueryTrace(user_id="1001", thread_id="t", question="q", root=root)
    assert len(caught.value.trace_id) == 32


def test_interrupted_trace_retains_started_event(tmp_path):
    trace = QueryTrace(user_id="1001", thread_id="test", question="q", root=tmp_path)
    assert len(trace.path.read_text(encoding="utf-8").splitlines()) == 1
    assert json.loads(trace.path.read_text(encoding="utf-8"))["event"] == "request_received"


def test_inspection_accepts_problem_id_and_marks_interruption(tmp_path):
    from scripts.inspect_query_trace import find_trace
    trace = QueryTrace(user_id="1001", thread_id="t", question="q", root=tmp_path)
    assert not find_trace(trace.error_id, tmp_path)["complete"]
    trace.finish("completed")
    assert find_trace(trace.trace_id, tmp_path)["complete"]
    with pytest.raises(ValueError):
        find_trace("../other", tmp_path)
