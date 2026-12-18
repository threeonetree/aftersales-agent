"""Append-only per-request SQL evidence, correlated with customer error IDs."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import threading
from time import perf_counter
import traceback
from uuid import uuid4

from utils.model_errors import redact_diagnostics
from utils.path_tool import get_abs_path


def business_today():
    return datetime.now(timezone(timedelta(hours=8))).date()


def redact_trace(value):
    if isinstance(value, dict):
        return {str(k): "[已隐藏]" if re.search(r"api.?key|password|authorization|secret", str(k), re.I)
                else redact_trace(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_trace(v) for v in value]
    if isinstance(value, str):
        value = redact_diagnostics(value)
        value = re.sub(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}", "[已隐藏邮箱]", value)
        return re.sub(r"(?<!\d)1[3-9]\d{9}(?!\d)", "[已隐藏手机号]", value)[:16000]
    return value


class QueryTraceError(RuntimeError):
    pass


class QueryTrace:
    def __init__(self, *, user_id, thread_id, question, root=None, today=None):
        self.trace_id = uuid4().hex
        self.error_id = self.trace_id[:12]
        self.started = perf_counter()
        self.events = []
        self._lock = threading.RLock()
        self.path = Path(root or get_abs_path("logs/sql")) / str(today or business_today()) / f"{self.trace_id}.jsonl"
        self.emit("request_received", user_id=str(user_id), thread_id=thread_id,
                  question=question, business_date=str(today or business_today()))

    def emit(self, event, **details):
        with self._lock:
            record = redact_trace({"trace_id": self.trace_id, "error_id": self.error_id,
                                   "sequence": len(self.events) + 1,
                                   "timestamp": datetime.now(timezone.utc).isoformat(),
                                   "event": event, **details})
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as output:
                    output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    output.flush()
            except (OSError, ValueError, TypeError) as error:
                failure = QueryTraceError("查询追踪写入失败")
                failure.trace_id = self.trace_id
                raise failure from error
            self.events.append(record)

    def finish(self, status, **details):
        self.emit("request_finished", status=status, elapsed_ms=round((perf_counter() - self.started) * 1000, 3), **details)

    def fail(self, stage, error, status="failed"):
        self.emit("request_failed", stage=stage, error_type=type(error).__name__,
                  message=str(error), traceback="".join(traceback.format_exception(type(error), error, error.__traceback__)))
        self.finish(status)

    def summary(self):
        return {"trace_id": self.trace_id, "error_id": self.error_id, "path": str(self.path), "events": self.events}
