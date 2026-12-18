"""Monthly Text-to-SQL orchestration with typed plans and durable request evidence."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field, model_validator

from model.multimodal_options import json_model
from services.sql_executor import SqlQueryError, execute_sql
from services.usage_database import METRICS, MONTH_PATTERN
from utils.path_tool import get_abs_path
from utils.query_trace import QueryTrace, business_today


METRIC_TERMS = ("覆盖率", "覆盖情况", "覆盖得", "清扫面积", "清扫效率", "平方米", "平米", "㎡",
                "主刷寿命", "主刷剩", "主刷还剩", "滤网剩余", "滤网还剩", "滤网余量", "滤网比例", "滤网寿命", "耗材余量")
UNKNOWN_TERMS = ("运行温度", "清扫次数", "清扫时长", "清洁次数", "运行时长", "用电量")
DATA_TERMS = ("使用记录", "清扫记录", "使用情况", "清洁记录", "运行记录")
ANALYSIS_TERMS = ("平均", "最高", "最低", "最多", "最少", "低于", "高于", "超过", "比较", "对比", "变化", "趋势", "多少", "哪些", "哪月", "哪个月", "查询", "查看", "查一下", "显示", "列出", "统计")
PERIOD_PATTERN = re.compile(r"今年|去年|前年|上半年|下半年|季度|全年|每个?月|所有月份|历史|半年|最近|近[一二两三四五六七八九十\d]+个?月|至|到|和|、|[~～]")
FOLLOW_UP_PATTERN = re.compile(r"^(?:那|只看|改成|换成|再查|筛选|上半年|下半年|今年|去年|前年|本月|上月|最近|近\d|\d{4}[-年/])")
NATURAL_DATA_PATTERNS = (
    re.compile(r"(?:我的|我这台).*刷子.*(?:还能用|还剩|剩余|寿命)"),
    re.compile(r"(?:现在|最近|本月).*全屋.*(?:打扫到|清扫到|扫到)"),
    re.compile(r"每天.*(?:干多少活|扫多少平方米|扫多大面积)"),
    re.compile(r"(?:我的|我这台).*滤网.*(?:使用情况|怎么样)"),
)


def is_device_lifetime_request(question):
    return bool(re.search(r"(?:机器人|这台机器|整机|机器本身).*(?:还能用多久|还能用多长|剩余寿命)", question))


def normalize_relative_years(question, today):
    offsets = {"今年": 0, "去年": 1, "前年": 2}
    return re.sub(r"(?<!大)(今年|去年|前年)年?",
                  lambda match: f"{today.year - offsets[match[1]]}年", question)


def is_analytics_request(question: str, previous_plan=None) -> bool:
    if "报告" in question:
        return False
    if any(term in question for term in ("是什么", "什么意思", "怎么提高", "如何提高", "怎么清理", "怎么更换", "如何更换", "额定", "工作温度")):
        return False
    if is_device_lifetime_request(question) or any(pattern.search(question) for pattern in NATURAL_DATA_PATTERNS):
        return True
    if any(term in question for term in UNKNOWN_TERMS):
        return True
    if any(term in question for term in METRIC_TERMS):
        return (any(term in question for term in ANALYSIS_TERMS)
                or bool(re.search(r"\d|月份|上月|本月|剩余|帮我查", question))
                or bool(PERIOD_PATTERN.search(question)))
    if any(term in question for term in DATA_TERMS):
        full_months = re.findall(r"\d{4}[-年/]\d{1,2}", question)
        return (bool(PERIOD_PATTERN.search(question)) or len(full_months) > 1
                or bool(re.search(r"\d{1,2}\s*[-~～至到]\s*\d{1,2}\s*月", question))
                or bool(re.search(r"\d{4}年", question) and not full_months))
    return bool(previous_plan and FOLLOW_UP_PATTERN.search(question))


class QueryPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["query", "clarify", "unsupported"]
    metric: Literal["coverage_pct", "daily_clean_area_m2", "main_brush_remaining_days", "hepa_remaining_pct"] | None = None
    operation: Literal["list", "average", "min", "max", "compare", "count"] = "list"
    start_month: str | None = None
    end_month: str | None = None
    question: str = Field(default="", max_length=600)
    sql: str = Field(default="", max_length=8000)
    params: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_period(self):
        for month in (self.start_month, self.end_month):
            if month is not None and (not MONTH_PATTERN.fullmatch(month) or month.startswith("0000")):
                raise ValueError("Month must use YYYY-MM")
        if bool(self.start_month) != bool(self.end_month):
            raise ValueError("Specify both period boundaries or neither")
        if self.start_month and self.start_month > self.end_month:
            raise ValueError("Start month must precede end month")
        if self.status == "query" and not self.sql.strip():
            raise ValueError("A query needs SQL")
        if self.status != "query" and not self.question.strip():
            raise ValueError("A clarification or unsupported result needs an explanation")
        if self.status == "query" and self.operation != "list" and self.metric is None:
            raise ValueError("An aggregate or comparison requires a metric")
        return self


@dataclass
class QueryOutcome:
    response: str
    status: str
    plan: dict | None
    trace: dict
    columns: list[str] = field(default_factory=list)
    rows: list[list] = field(default_factory=list)


def _format_value(value):
    if value is None:
        return "缺失"
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_result(plan, result, records):
    period = f"{plan.start_month} 至 {plan.end_month}" if plan.start_month else "全部已有月份"
    metric_name, unit, _ = METRICS[plan.metric] if plan.metric else ("已有月度指标", "", "")
    valid = sum(record.get(plan.metric) is not None for record in records) if plan.metric else len(records)
    prefix = f"查询范围为{period}，共有 {len(records)} 个月的记录。"
    if plan.metric:
        prefix += f"其中 {valid} 个月有{metric_name}，{len(records) - valid} 个月该指标缺失。"
    if not records or valid == 0:
        return prefix + "\n\n该范围内暂无所需指标数据。", "no_data"
    if not result.rows:
        return prefix + "\n\n没有符合筛选条件的记录。", "no_data"
    if all(value is None for row in result.rows for value in row):
        return prefix + "\n\n查询结果为空。", "no_data"
    labels = {name: f"{label}（{u}）" for name, (label, u, _) in METRICS.items()}
    labels.update({"month": "月份", "value": f"{metric_name}（{unit}）", "count": "月份数"})
    table = ["| " + " | ".join(labels.get(c, c) for c in result.columns) + " |",
             "| " + " | ".join("---" for _ in result.columns) + " |"]
    table.extend("| " + " | ".join(_format_value(v) for v in row) + " |" for row in result.rows)
    summary = f"找到 {len(result.rows)} 条符合条件的月度结果。"
    notes = []
    value_column = "value" if "value" in result.columns else plan.metric
    if plan.operation == "list" and len(result.rows) == 1 and plan.metric in result.columns and "month" in result.columns:
        value = result.rows[0][result.columns.index(plan.metric)]
        month = result.rows[0][result.columns.index("month")]
        if isinstance(value, (int, float)):
            summary = f"{month} 月度记录中的{metric_name}为 {_format_value(value)} {unit}。"
            if plan.metric == "coverage_pct":
                summary += "该月记录未达到全覆盖。" if value < 100 else "该月记录显示全覆盖。"
                notes.append("覆盖率来自月度摘要，无法据此确认每次清扫或每个房间的完成情况。")
    if plan.operation in ("average", "min", "max") and value_column in result.columns:
        index = result.columns.index(value_column)
        value = result.rows[0][index]
        if isinstance(value, (int, float)):
            operation_name = {"average": "平均", "min": "最低", "max": "最高"}[plan.operation]
            summary = f"这段时间的{metric_name}{operation_name}为 {_format_value(value)} {unit}。"
            if plan.operation in ("min", "max") and "month" in result.columns:
                month_index = result.columns.index("month")
                months = "、".join(str(row[month_index]) for row in result.rows)
                summary += f"对应月份为 {months}。"
    if plan.operation == "count" and "count" in result.columns:
        count = result.rows[0][result.columns.index("count")]
        summary = f"符合条件的月份共有 {_format_value(count)} 个。"
    if plan.operation == "average":
        notes.append("平均值按有数据月份的算术平均计算。")
    if plan.operation == "compare" and plan.metric in result.columns and len(result.rows) == 2:
        index = result.columns.index(plan.metric)
        left, right = (row[index] for row in result.rows)
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            difference_unit = "个百分点" if unit == "%" else unit
            month_index = result.columns.index("month") if "month" in result.columns else None
            left_month = str(result.rows[0][month_index]) if month_index is not None else "第一个月"
            right_month = str(result.rows[1][month_index]) if month_index is not None else "第二个月"
            if right == left:
                summary = f"{right_month} 与 {left_month} 的{metric_name}持平，均为 {_format_value(left)} {unit}。"
            else:
                direction = "增加" if right > left else "减少"
                summary = f"{right_month} 比 {left_month} 的{metric_name}{direction} {_format_value(abs(right - left))} {difference_unit}。"
    if result.truncated:
        notes.append("结果超过展示上限，本次只展示前 100 行。")
    return "\n\n".join([summary, prefix, *notes, "\n".join(table)]), "completed"


class SqlQueryService:
    def __init__(self, model, user_data, *, trace_root=None, today=None):
        self.model = model
        self.user_data = user_data
        self.trace_root = trace_root
        self.today = today
        self.prompt = Path(get_abs_path("prompts/sql_query_prompt.txt")).read_text(encoding="utf-8")
        sources = [Path(__file__), Path(get_abs_path("services/sql_executor.py")),
                   Path(get_abs_path("services/usage_database.py"))]
        self.implementation_version = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()

    def _device_lifetime_evidence(self, records, trace, today):
        """Answer the unsupported prediction with dated, scoped evidence only."""
        current_month = today.strftime("%Y-%m")
        eligible = [r for r in records if r["month"] <= current_month]
        reference_month = max((r["month"] for r in eligible), default=None)
        scoped = [r for r in eligible if r["month"] == reference_month]
        plan = QueryPlan(status="query", metric=None, start_month=reference_month, end_month=reference_month,
                         sql="SELECT month, coverage_pct, daily_clean_area_m2, main_brush_remaining_days, hepa_remaining_pct "
                             "FROM usage_monthly WHERE month = :reference_month ORDER BY month",
                         params={"reference_month": reference_month})
        trace.emit("capability_limited", capability="device_remaining_life", reason="insufficient_device_life_data",
                   requested_month=current_month, reference_month=reference_month)
        trace.emit("plan_generated", attempt_id=1, source="policy_evidence_query", plan=plan.model_dump())
        result = execute_sql(plan.sql, plan.params, scoped, trace)
        evidence, evidence_status = render_result(plan, result, scoped)
        response = ("现有数据不足以可靠预估这台机器还能使用多久。主刷和滤网属于可更换耗材，"
                    "其剩余寿命或比例不能换算成整机寿命；目前也缺少实际清扫频次、整机健康和退化依据。")
        if reference_month:
            if reference_month < current_month:
                response += f"\n\n以下仅为 {reference_month} 的历史参考，不能代表当前状态。"
            else:
                response += f"\n\n以下为 {reference_month} 月度记录中的相关数据。"
        response += "\n\n" + evidence
        trace.emit("answer_created", response=response)
        trace.finish("unsupported", reason="insufficient_device_life_data", evidence_status=evidence_status)
        return QueryOutcome(response, "unsupported", plan.model_dump(), trace.summary(), result.columns, result.rows)

    def execute(self, question, user_id, thread_id, previous_plan=None):
        today = self.today or business_today()
        trace = QueryTrace(user_id=user_id, thread_id=thread_id, question=question,
                           root=self.trace_root, today=today)
        stage = "data_loading"
        try:
            named_users = re.findall(r"用户\s*(?:ID|id)?\s*[:：]?\s*(\d+)", question)
            if any(named != str(user_id) for named in named_users):
                response = "当前仅支持查询页面所选用户的使用数据。"
                trace.emit("query_rejected", reason="different_user_requested")
                trace.finish("unsupported")
                return QueryOutcome(response, "unsupported", None, trace.summary())
            records, metadata = self.user_data.monthly_rows(user_id)
            trace.emit("data_loaded", **metadata, available_months=[r["month"] for r in records], scoped_records=len(records),
                       prompt_version=hashlib.sha256(self.prompt.encode()).hexdigest(),
                       implementation_version=self.implementation_version,
                       requested_model=getattr(self.model, "model_name", None),
                       http_retry_config=getattr(self.model, "max_retries", None))
            normalized_question = normalize_relative_years(question, today)
            trace.emit("question_normalized", question=normalized_question, business_date=str(today))
            if is_device_lifetime_request(question):
                stage = "capability_evidence_query"
                return self._device_lifetime_evidence(records, trace, today)
            payload = {"question": question, "normalized_question": normalized_question,
                       "business_date": str(today), "current_user": str(user_id),
                       "available_months": [r["month"] for r in records], "previous_plan": previous_plan}
            stage = "sql_generation"
            last_error = None
            for attempt in (1, 2):
                if last_error:
                    payload["repair_error"] = str(last_error)
                trace.emit("model_started", attempt_id=attempt)
                started = perf_counter()
                message = json_model(self.model, 2000).invoke([
                    SystemMessage(content=self.prompt), HumanMessage(content=json.dumps(payload, ensure_ascii=False))])
                trace.emit("model_finished", attempt_id=attempt, elapsed_ms=round((perf_counter() - started) * 1000, 3),
                           output=message.content, response_metadata=getattr(message, "response_metadata", {}),
                           usage_metadata=getattr(message, "usage_metadata", None))
                try:
                    if getattr(message, "response_metadata", {}).get("finish_reason") == "length":
                        raise ValueError("SQL output was truncated")
                    if not isinstance(message.content, str) or len(message.content) > 16000:
                        raise ValueError("Invalid SQL plan response")
                    plan = QueryPlan.model_validate(json.loads(message.content))
                except (ValueError, TypeError) as error:
                    trace.emit("plan_rejected", attempt_id=attempt, reason=str(error))
                    if attempt == 2:
                        raise SqlQueryError("模型查询输出格式不完整", repairable=True) from error
                    last_error = SqlQueryError("Return a valid JSON plan matching the supplied schema", repairable=True)
                    continue
                trace.emit("plan_generated", attempt_id=attempt, plan=plan.model_dump())
                if plan.status != "query":
                    trace.emit("answer_created", response=plan.question)
                    trace.finish(plan.status)
                    return QueryOutcome(plan.question, plan.status, plan.model_dump(), trace.summary(), [], [])
                scoped = [r for r in records if plan.start_month is None or plan.start_month <= r["month"] <= plan.end_month]
                stage = "sql_execution"
                try:
                    result = execute_sql(plan.sql, plan.params, scoped, trace, attempt_id=attempt)
                except SqlQueryError as error:
                    if error.repairable and attempt == 1:
                        payload["previous_sql"] = plan.sql
                        last_error = error
                        stage = "sql_generation"
                        continue
                    raise
                stage = "answer_rendering"
                response, status = render_result(plan, result, scoped)
                trace.emit("answer_created", response=response)
                trace.finish(status)
                return QueryOutcome(response, status, plan.model_dump(), trace.summary(), result.columns, result.rows)
        except Exception as error:
            error.trace_id = trace.trace_id
            status = "rejected" if isinstance(error, SqlQueryError) and not error.repairable else "failed"
            trace.fail(getattr(error, "stage", stage), error, status)
            raise
