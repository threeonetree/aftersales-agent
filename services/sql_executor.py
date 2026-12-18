"""Validated SELECT execution against a request-local, current-user SQLite snapshot."""

from __future__ import annotations

from dataclasses import dataclass
import math
import sqlite3
from time import perf_counter

import sqlglot
from sqlglot import exp

from services.usage_database import METRICS


COLUMNS = {"month", *METRICS}
FUNCTIONS = {"AVG", "MIN", "MAX", "COUNT", "ROUND", "SUM", "ABS", "NULLIF"}


class SqlQueryError(ValueError):
    def __init__(self, message, *, repairable=False, stage="sql_validation"):
        super().__init__(message)
        self.repairable = repairable
        self.stage = stage


@dataclass
class SqlResult:
    columns: list[str]
    rows: list[list]
    truncated: bool
    elapsed_ms: float


def validate_sql(sql: str, params: dict) -> None:
    if not isinstance(sql, str) or not sql.strip() or len(sql) > 8000:
        raise SqlQueryError("SQL must be a nonempty query of at most 8000 characters", repairable=True)
    try:
        statements = sqlglot.parse(sql, read="sqlite")
    except sqlglot.errors.ParseError as error:
        raise SqlQueryError("Invalid SQLite query syntax", repairable=True) from error
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        raise SqlQueryError("Only one SELECT query is allowed")
    tree = statements[0]
    tables = list(tree.find_all(exp.Table))
    if not tables or any(t.name != "usage_monthly" or t.db or t.catalog for t in tables):
        raise SqlQueryError("Only the scoped usage_monthly table can be read")
    if tree.args.get("with_") or any(isinstance(n, (exp.Union, exp.Intersect, exp.Except)) for n in tree.walk()):
        raise SqlQueryError("CTEs and set operations are outside the supported query scope")
    aliases = {a.alias for a in tree.find_all(exp.Alias)}
    if not aliases <= COLUMNS | {"value", "count"}:
        raise SqlQueryError("Result aliases must use metric names, month, value or count", repairable=True)
    if any(c.name not in COLUMNS | aliases for c in tree.find_all(exp.Column)):
        raise SqlQueryError("Unknown monthly metric or column", repairable=True)
    for function in tree.find_all(exp.Func):
        # SQLGlot also classifies boolean conjunctions as Func nodes.
        if isinstance(function, (exp.And, exp.Or)):
            continue
        name = function.name.upper() if isinstance(function, exp.Anonymous) else function.sql_name().upper()
        if name not in FUNCTIONS:
            raise SqlQueryError(f"Function {name} is outside the supported query scope")
    if len(params) > 20 or any(not isinstance(k, str) for k in params):
        raise SqlQueryError("Invalid parameter mapping", repairable=True)
    if any(not isinstance(v, (str, int, float, type(None))) or isinstance(v, bool)
           or isinstance(v, float) and not math.isfinite(v) for v in params.values()):
        raise SqlQueryError("Parameters must be finite scalar values", repairable=True)


def execute_sql(sql, params, records, trace, *, attempt_id=1, max_rows=100, timeout_seconds=1.0,
                instruction_budget=100000):
    trace.emit("sql_validation_started", attempt_id=attempt_id, sql=sql, params=params)
    try:
        validate_sql(sql, params)
    except SqlQueryError as error:
        trace.emit("sql_validation_finished", attempt_id=attempt_id, passed=False,
                   repairable=error.repairable, reason=str(error), executed=False)
        raise
    trace.emit("sql_validation_finished", attempt_id=attempt_id, passed=True)
    started = perf_counter()
    connection = sqlite3.connect(":memory:")
    try:
        definitions = ", ".join(f"{name} REAL" for name in METRICS)
        connection.execute(f"CREATE TABLE usage_monthly (month TEXT, {definitions})")
        connection.executemany("INSERT INTO usage_monthly VALUES (?, ?, ?, ?, ?)",
                               [(r["month"], *(r[name] for name in METRICS)) for r in records])
        connection.commit()
        connection.execute("PRAGMA query_only = ON")

        def authorize(action, first, second, database, source):
            if action == sqlite3.SQLITE_SELECT:
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ and first == "usage_monthly" and (second in COLUMNS or second == ""):
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_FUNCTION and str(second).upper() in FUNCTIONS:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        instructions = 0

        def progress():
            nonlocal instructions
            instructions += 100
            return int(instructions > instruction_budget or perf_counter() - started > timeout_seconds)

        connection.set_authorizer(authorize)
        connection.set_progress_handler(progress, 100)
        trace.emit("sql_execution_started", attempt_id=attempt_id, sql=sql, params=params,
                   scoped_records=len(records), max_rows=max_rows)
        try:
            cursor = connection.execute(sql, params)
            columns = [entry[0] for entry in cursor.description]
            rows = [list(row) for row in cursor.fetchmany(max_rows + 1)]
            if any(isinstance(v, float) and not math.isfinite(v) for row in rows for v in row):
                raise SqlQueryError("Query produced non-finite numbers", stage="sql_execution")
        except sqlite3.Error as error:
            repairable = any(s in str(error).lower() for s in ("syntax error", "no such column", "binding parameter"))
            trace.emit("sql_execution_failed", attempt_id=attempt_id, error_type=type(error).__name__,
                       message=str(error), repairable=repairable)
            raise SqlQueryError(str(error), repairable=repairable, stage="sql_execution") from error
        elapsed = round((perf_counter() - started) * 1000, 3)
        result = SqlResult(columns, rows[:max_rows], len(rows) > max_rows, elapsed)
        trace.emit("sql_execution_finished", attempt_id=attempt_id, columns=columns,
                   row_count=len(result.rows), truncated=result.truncated, rows=result.rows, elapsed_ms=elapsed)
        return result
    finally:
        connection.close()
