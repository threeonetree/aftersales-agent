"""Gold-free evaluation targets. No target accepts the dataset Case/Gold objects."""

from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from agent.personal_data_route import route_personal_data_request
from agent.report_prompt_state import report_mode_active
from agent.tool_context import profile_city_result, tool_source_guidance
from evals.benchmark.assets import ROOT
from evals.benchmark.scoring import canonical
from evals.benchmark.model_output import message_text, require_complete


class BudgetExceeded(RuntimeError):
    pass


class FixtureData:
    def __init__(self, fixture):
        self.fixture = fixture

    def available_months(self, user_id):
        return sorted(self.fixture.get("records", {}).get(str(user_id), {}))

    def get_usage_record(self, user_id, month):
        return self.fixture.get("records", {}).get(str(user_id), {}).get(month)


class FixtureTools:
    def __init__(self, registry, fixture, case_input, report_month=None):
        self.registry = {t["function"]["name"]: t["function"] for t in registry["tools"]}
        self.fixture = fixture
        self.input = case_input
        self.report_month = report_month
        self.calls = []

    def call(self, name, arguments):
        schema = self.registry.get(name, {}).get("parameters")
        if not schema:
            code, payload = "unknown_tool", {"available": False, "error": "Unknown tool"}
        elif (not isinstance(arguments, dict) or set(arguments) != set(schema["required"])
              or any(not isinstance(v, str) for v in arguments.values())):
            code, payload = "invalid_arguments", {"available": False, "error": "Invalid tool arguments"}
        elif name == "get_user_id":
            code, payload = "ok", self.input.user_id
        elif name == "get_user_location":
            city = self.fixture.get("profiles", {}).get(self.input.user_id, {}).get("city")
            code, payload = "ok", profile_city_result(self.input.user_id, city)
        elif name == "fill_context_for_report":
            code = "ok" if self.report_month else "permission_denied"
            payload = "Report context is ready." if self.report_month else "Report context is unavailable."
        elif name == "fetch_external_data":
            if arguments["user_id"] != self.input.user_id or arguments["month"] != self.report_month or not self.report_month:
                code, payload = "permission_denied", {"found": False, "error": "Only the selected user's approved report month is allowed"}
            else:
                record = FixtureData(self.fixture).get_usage_record(self.input.user_id, self.report_month)
                code, payload = "ok", {"found": bool(record), "user_id": self.input.user_id,
                                       "month": self.report_month, "record": record}
        else:
            code, payload = "unmatched_fixture", {"available": False, "error": "No fixture matches these arguments"}
            for row in self.fixture.get("responses", []):
                if row["name"] != name:
                    continue
                if not all(canonical(arguments.get(k)) == canonical(v) for k, v in row.get("arguments", {}).items()):
                    continue
                if not all(re.search(p, arguments.get(k, ""), re.I) for k, p in row.get("argument_patterns", {}).items()):
                    continue
                code, payload = row.get("code", "ok"), row["response"]
                break
        result = {"name": name, "arguments": arguments, "code": code, "ok": code == "ok", "response": payload}
        self.calls.append(result)
        return payload


def model_event(message):
    return {"output": message_text(message), "tool_calls": getattr(message, "tool_calls", []),
            "usage_metadata": getattr(message, "usage_metadata", None),
            "response_metadata": getattr(message, "response_metadata", {})}


def recorded_invoke(model, messages, events, *, request_policy=None):
    event = {"status": "started"}
    if request_policy is not None:
        event["request_policy"] = request_policy
    events.append(event)
    try:
        message = model.invoke(messages)
    except Exception as error:
        event.update(status="failed", error_type=type(error).__name__)
        raise
    event.update(status="finished", **model_event(message))
    return message


def run_rag_target(case_input, environment, contexts, model):
    prompt = (ROOT / "prompts/rag_summarize.txt").read_text(encoding="utf-8")
    context = "\n\n".join(f"【参考资料{i}】{c['text']}" for i, c in enumerate(contexts, 1))
    events = []
    try:
        message = recorded_invoke(model, [HumanMessage(content=prompt.format(input=case_input.question, context=context))], events)
        text = message_text(message)
        if not text.strip():
            raise ValueError("RAG model returned no text")
        require_complete(message, "RAG")
        return {"response": text, "calls": [], "model_events": events,
                "execution_path": "rag_generation_component"}
    except Exception as error:
        error.evaluation_evidence = {"response": "", "calls": [], "model_events": events,
                                     "execution_path": "rag_generation_component"}
        raise


def tool_system_prompt(messages, report_month, case_input):
    filename = "report_prompt.txt" if report_month and report_mode_active(messages) else "main_prompt.txt"
    text = (ROOT / "prompts" / filename).read_text(encoding="utf-8")
    text += f"\n本轮业务日期：{case_input.business_date.isoformat()}。"
    if report_month:
        text += (f"\n本轮已由程序验证：用户ID={case_input.user_id}，报告月份={report_month}。"
                 "将用户的相对月份或简短月份回复按此月份理解。只查询并报告该月。")
    else:
        text += ("\n本轮未授权生成使用报告。不得调用报告工具或生成个人使用报告；"
                 "需要使用记录时，请用户明确提出查询或报告请求并指定月份。")
    return text + tool_source_guidance(messages)


def run_tool_target(case_input, environment, registry, fixture, model, *, max_model_calls=4, max_tool_calls=6):
    data = FixtureData(fixture)
    route = route_personal_data_request(case_input.question, case_input.user_id, data, today=case_input.business_date)
    if route.handled:
        return {"response": route.response, "calls": [], "model_events": [], "execution_path": "production_personal_data_router"}
    tools = FixtureTools(registry, fixture, case_input, route.report_month)
    messages = [HumanMessage(content=case_input.question)]
    events = []
    try:
        bound = model.bind_tools(registry["tools"])
        for index in range(max_model_calls):
            remaining = max_model_calls - index
            final_only = remaining == 1 or len(tools.calls) >= max_tool_calls
            request_model = bound.bind(tool_choice="none") if final_only else bound
            prompt = tool_system_prompt(messages, route.report_month, case_input)
            prompt += (f"\n本轮剩余模型请求（含本次）：{remaining}；剩余工具执行次数：{max_tool_calls - len(tools.calls)}。"
                       "最后一次模型请求只输出最终答复，不调用工具。已有使用记录时先完成报告；"
                       "信息不足则说明缺失，不得编造或继续查询。")
            message = recorded_invoke(request_model, [SystemMessage(content=prompt), *messages], events,
                                      request_policy={"final_answer_only": final_only,
                                                      "remaining_model_calls": remaining,
                                                      "remaining_tool_calls": max_tool_calls - len(tools.calls)})
            messages.append(message)
            require_complete(message, "Tool-policy")
            if getattr(message, "invalid_tool_calls", None):
                raise ValueError("Model returned malformed tool calls")
            calls = getattr(message, "tool_calls", [])
            if calls and final_only:
                # Preserve the attempted call in model_events, but do not execute
                # a tool after the final answer opportunity has been reserved.
                raise BudgetExceeded("Final answer required; model requested another tool")
            if not calls:
                text = message_text(message)
                if not text.strip():
                    raise ValueError("Tool-policy model returned no final answer")
                return {"response": text, "calls": tools.calls, "model_events": events,
                        "execution_path": "bounded_tool_policy_component"}
            for call in calls:
                if len(tools.calls) >= max_tool_calls:
                    raise BudgetExceeded("Tool-call budget exhausted")
                payload = tools.call(call["name"], call["args"])
                tools.calls[-1]["model_round"] = len(events)
                messages.append(ToolMessage(content=payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False),
                                            name=call["name"], tool_call_id=call["id"]))
        raise BudgetExceeded("Model-call budget exhausted")
    except Exception as error:
        error.evaluation_evidence = {"response": "", "calls": tools.calls, "model_events": events,
                                     "execution_path": "bounded_tool_policy_component"}
        raise
