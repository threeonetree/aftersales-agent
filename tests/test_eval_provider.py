"""Protocol and credential isolation checks use mocked HTTP, never paid APIs."""

import json
from dataclasses import replace

import httpx
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
import pytest

from evals import probe_model
from evals.benchmark import live_model
from evals.benchmark.live_model import ChatSettings, chat_client, load_chat_settings
from evals.benchmark.model_output import message_text, require_complete
from evals.benchmark.runner import terminal_provider_error
from utils.model_errors import ModelConfigurationError, redact_diagnostics


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    monkeypatch.setattr(live_model, "load_dotenv", lambda *a, **kw: None)
    for name in (*live_model.CUSTOM_FIELDS, "DASHSCOPE_API_KEY", "DASHSCOPE_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


def custom(monkeypatch, *, complete=True):
    monkeypatch.setenv("EVAL_API_KEY", "relay-private-test-value")
    monkeypatch.setenv("EVAL_BASE_URL", "https://relay.example/v1")
    if complete:
        monkeypatch.setenv("EVAL_MODEL", "demo-model")
        monkeypatch.setenv("EVAL_API_PROTOCOL", "chat_completions")


def settings(protocol):
    return ChatSettings("custom", "relay-private-test-value", "https://relay.example/v1",
                        "demo-model", protocol, None)


def response_payload(protocol, text="OK", tool_call=False):
    if protocol == "chat_completions":
        message = {"role": "assistant", "content": text}
        if tool_call:
            message.update(content=None, tool_calls=[{"id": "call-1", "type": "function",
                "function": {"name": "get_user_location", "arguments": "{}"}}])
        return {"id": "chat-test", "object": "chat.completion", "created": 1, "model": "demo-model",
                "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tool_call else "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
    output = [{"id": "msg-test", "type": "message", "role": "assistant", "status": "completed",
               "content": [{"type": "output_text", "text": text, "annotations": []}]}]
    if tool_call:
        output = [{"id": "fc-test", "type": "function_call", "call_id": "call-1",
                   "name": "get_user_location", "arguments": "{}", "status": "completed"}]
    return {"id": "resp-test", "object": "response", "created_at": 1, "model": "demo-model",
            "status": "completed", "output": output, "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}


def test_partial_relay_configuration_cannot_fall_back_to_bailian(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "bailian-private-test-value")
    custom(monkeypatch, complete=False)
    with pytest.raises(ModelConfigurationError, match="EVAL_MODEL, EVAL_API_PROTOCOL"):
        load_chat_settings()
    listing = load_chat_settings(require_model=False)
    assert listing.provider == "custom" and listing.model == ""
    with pytest.raises(ModelConfigurationError, match="Generation requires"):
        chat_client(listing)


def test_keys_stay_separate_and_public_settings_do_not_include_credentials(monkeypatch):
    custom(monkeypatch)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "bailian-private-test-value")
    resolved = load_chat_settings()
    assert resolved.api_key == "relay-private-test-value" and resolved.temperature is None
    assert "private-test-value" not in repr(resolved) + json.dumps(resolved.public())
    assert redact_diagnostics("error relay-private-test-value") == "error [已隐藏 Key]"
    # Embedding still requires Bailian credentials, never the relay key.
    monkeypatch.delenv("DASHSCOPE_API_KEY")
    with pytest.raises(ModelConfigurationError, match="DASHSCOPE_API_KEY"):
        live_model.embedding_client()


@pytest.mark.parametrize("bad_url", ["https://user:password@relay.example/v1", "https://relay.example/v1?key=private",
                                   "https://relay.example/v1/responses", "https://relay.example/v1/chat/completions"])
def test_full_endpoint_or_credential_url_is_rejected(monkeypatch, bad_url):
    custom(monkeypatch)
    monkeypatch.setenv("EVAL_BASE_URL", bad_url)
    with pytest.raises(ModelConfigurationError) as error:
        load_chat_settings()
    assert bad_url not in str(error.value)


@pytest.mark.parametrize("protocol,path", [("chat_completions", "/v1/chat/completions"), ("responses", "/v1/responses")])
def test_real_sdk_uses_only_selected_protocol_without_qwen_parameters(protocol, path):
    requests = []
    def handle(request):
        requests.append(request)
        return httpx.Response(200, json=response_payload(protocol))
    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        model = chat_client(settings(protocol), http_client=http)
        result = model.invoke([HumanMessage(content="test")])
    assert message_text(result) == "OK" and len(requests) == 1
    assert requests[0].url.path == path
    payload = json.loads(requests[0].content)
    assert "enable_thinking" not in payload and "temperature" not in payload
    assert payload["max_output_tokens" if protocol == "responses" else "max_completion_tokens"] == 1600
    assert requests[0].headers["authorization"] == "Bearer relay-private-test-value"
    if protocol == "responses":
        assert payload["store"] is False


def test_bailian_default_retains_non_thinking_chat_protocol(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "bailian-private-test-value")
    resolved = load_chat_settings()
    requests = []
    def handle(request):
        requests.append(request)
        return httpx.Response(200, json=response_payload("chat_completions"))
    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        chat_client(resolved, http_client=http).invoke("test")
    payload = json.loads(requests[0].content)
    assert requests[0].url.host == "dashscope.aliyuncs.com"
    assert payload["enable_thinking"] is False and payload["temperature"] == 0
    assert resolved.protocol == "chat_completions"


def test_legacy_token_budget_is_sent_without_duplicate_modern_parameter():
    requests = []
    def handle(request):
        requests.append(request)
        return httpx.Response(200, json=response_payload("chat_completions"))
    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        model = chat_client(replace(settings("chat_completions"), token_parameter="max_tokens"), http_client=http)
        model.invoke("test")
    payload = json.loads(requests[0].content)
    assert payload["max_tokens"] == 1600 and "max_completion_tokens" not in payload


@pytest.mark.parametrize("protocol", ["chat_completions", "responses"])
def test_tool_results_and_json_judge_format_use_selected_protocol(protocol):
    requests = []
    def handle(request):
        requests.append(request)
        return httpx.Response(200, json=response_payload(protocol, tool_call=len(requests) == 1))
    tool = {"type": "function", "function": {"name": "get_user_location", "description": "Configured city",
            "parameters": {"type": "object", "properties": {}, "required": []}}}
    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        model = chat_client(settings(protocol), http_client=http)
        bound = model.bind_tools([tool])
        first = bound.invoke([HumanMessage(content="city?")])
        assert first.tool_calls[0]["name"] == "get_user_location"
        final = bound.invoke([HumanMessage(content="city?"), first, ToolMessage(content="Beijing", tool_call_id="call-1")])
        assert message_text(final) == "OK"
        model.bind(response_format={"type": "json_object"}).invoke("Return JSON")
    second, judge = [json.loads(r.content) for r in requests[1:]]
    if protocol == "responses":
        assert any(x.get("type") == "function_call_output" and x["call_id"] == "call-1" and x["output"] == "Beijing"
                   for x in second["input"])
        assert judge["text"]["format"] == {"type": "json_object"}
    else:
        assert second["messages"][-1] == {"role": "tool", "content": "Beijing", "tool_call_id": "call-1"}
        assert judge["response_format"] == {"type": "json_object"}
    assert all("enable_thinking" not in json.loads(r.content) for r in requests)


def test_incomplete_response_cannot_be_treated_as_a_successful_answer():
    message = AIMessage(content=[{"type": "reasoning", "text": "not answer text"},
                                 {"type": "text", "text": "partial answer"}],
                        response_metadata={"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}})
    assert message_text(message) == "partial answer"
    with pytest.raises(ValueError, match="incomplete"):
        require_complete(message, "RAG")


@pytest.mark.parametrize("protocol", ["chat_completions", "responses"])
def test_final_answer_round_sends_tool_choice_none_on_both_protocols(protocol):
    requests = []
    def handle(request):
        requests.append(request)
        return httpx.Response(200, json=response_payload(protocol))
    tool = {"type": "function", "function": {"name": "get_user_location", "description": "Profile city only",
            "parameters": {"type": "object", "properties": {}, "required": []}}}
    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        model = chat_client(settings(protocol), http_client=http)
        message = model.bind_tools([tool]).bind(tool_choice="none").invoke("Give the final answer from existing information")
    assert message_text(message) == "OK" and len(requests) == 1
    assert json.loads(requests[0].content)["tool_choice"] == "none"


def test_default_probe_makes_no_request_and_hides_key(monkeypatch, capsys):
    custom(monkeypatch)
    monkeypatch.setattr(probe_model, "chat_client", lambda *a: pytest.fail("Inspection must not create a model client"))
    assert probe_model.main([]) == 0
    result = capsys.readouterr().out
    assert "relay-private-test-value" not in result
    assert json.loads(result)["generation_attempts"] == 0


def test_listing_needs_no_model_and_sends_one_get_only(monkeypatch, capsys):
    import openai
    custom(monkeypatch, complete=False)
    requests = []
    def handle(request):
        requests.append(request)
        return httpx.Response(200, json={"object": "list", "data": [
            {"id": "available-model", "object": "model", "created": 1, "owned_by": "provider"}]})
    original = openai.OpenAI
    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        monkeypatch.setattr(openai, "OpenAI", lambda **kw: original(**kw, http_client=http))
        assert probe_model.main(["--list-models"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["model_ids"] == ["available-model"] and result["generation_attempts"] == 0
    assert len(requests) == 1 and requests[0].method == "GET" and requests[0].url.path == "/v1/models"


def test_failed_paid_request_has_no_retry_or_protocol_fallback(monkeypatch, capsys):
    custom(monkeypatch)
    requests = []
    def handle(request):
        requests.append(request)
        return httpx.Response(429, json={"error": {"type": "insufficient_quota", "code": "insufficient_quota",
                                                  "message": "denied relay-private-test-value"}})
    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        monkeypatch.setattr(probe_model, "chat_client", lambda cfg: chat_client(cfg, http_client=http))
        assert probe_model.main(["--send"]) == 2
    output = capsys.readouterr().out
    assert len(requests) == 1 and "relay-private-test-value" not in output
    assert json.loads(output)["generation_attempts"] == 1
    assert terminal_provider_error(RuntimeError("insufficient_quota"))
    assert not terminal_provider_error(RuntimeError("rate_limit_exceeded"))
