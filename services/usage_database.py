"""Versioned, atomic import of monthly demo records into SQLite."""

from __future__ import annotations

import csv
from contextlib import closing, contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile


SCHEMA_VERSION = "usage-v1"
PARSER_VERSION = "monthly-metrics-v1"
METRICS = {
    "coverage_pct": ("清扫覆盖率", "%", r"覆盖率\s*[:：]\s*([-+]?\d+(?:\.\d+)?)\s*%"),
    "daily_clean_area_m2": ("日均清扫面积", "㎡", r"日均清扫\s*[:：]\s*([-+]?\d+(?:\.\d+)?)\s*㎡"),
    "main_brush_remaining_days": ("主刷剩余寿命", "天", r"主刷寿命\s*[:：]\s*剩余\s*([-+]?\d+)\s*天"),
    "hepa_remaining_pct": ("HEPA滤网剩余比例", "%", r"HEPA滤网\s*[:：]\s*剩余\s*([-+]?\d+(?:\.\d+)?)\s*%"),
}
MONTH_PATTERN = re.compile(r"\d{4}-(?:0[1-9]|1[0-2])\Z")
SCHEMA = """
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE users (user_id TEXT PRIMARY KEY, profile_json TEXT NOT NULL);
CREATE TABLE usage_monthly (
    user_id TEXT NOT NULL REFERENCES users(user_id),
    month TEXT NOT NULL,
    coverage_pct REAL CHECK (coverage_pct BETWEEN 0 AND 100),
    daily_clean_area_m2 REAL CHECK (daily_clean_area_m2 >= 0),
    main_brush_remaining_days INTEGER CHECK (main_brush_remaining_days >= 0),
    hepa_remaining_pct REAL CHECK (hepa_remaining_pct BETWEEN 0 AND 100),
    raw_json TEXT NOT NULL,
    PRIMARY KEY (user_id, month)
);
"""


def extract_metrics(record: dict) -> dict[str, float | None]:
    text = "\n".join(str(v) for v in record.values())
    values = {}
    for name, (_, unit, pattern) in METRICS.items():
        matches = re.findall(pattern, text, re.IGNORECASE)
        if len(matches) > 1:
            raise ValueError(f"Ambiguous metric {name} in monthly record")
        value = float(matches[0]) if matches else None
        if value is not None and (value < 0 or (unit == "%" and value > 100)):
            raise ValueError(f"Out-of-range metric {name}")
        values[name] = value
    return values


def source_data(profiles_path: Path, records_path: Path):
    records_bytes = records_path.read_bytes()
    profiles_bytes = profiles_path.read_bytes() if profiles_path.exists() else b"{}"
    fingerprint = hashlib.sha256(
        SCHEMA_VERSION.encode() + PARSER_VERSION.encode() + profiles_bytes + b"\0" + records_bytes
    ).hexdigest()
    profiles = json.loads(profiles_bytes.decode("utf-8-sig"))
    if not isinstance(profiles, dict):
        raise ValueError("User profiles must be a JSON object")
    reader = csv.DictReader(io.StringIO(records_bytes.decode("utf-8-sig")))
    if not reader.fieldnames or not {"用户ID", "时间"} <= set(reader.fieldnames):
        raise ValueError("Usage record CSV must contain user ID and month columns")
    records = list(reader)
    seen = set()
    for record in records:
        if any(not isinstance(value, str) for value in record.values()):
            raise ValueError("Usage record CSV has an inconsistent number of columns")
        user, month = record.get("用户ID"), record.get("时间")
        if not user or not month or not MONTH_PATTERN.fullmatch(month) or month[:4] == "0000":
            raise ValueError("Usage record has invalid user ID or month")
        if (user, month) in seen:
            raise ValueError(f"Duplicate user/month record: {user}/{month}")
        seen.add((user, month))
    return fingerprint, profiles, records


def import_usage_database(profiles_path, records_path, database_path) -> dict:
    """Build a complete replacement beside the destination, then atomically install it."""
    profiles_path, records_path, destination = map(Path, (profiles_path, records_path, database_path))
    fingerprint, profiles, records = source_data(profiles_path, records_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="usage-", suffix=".sqlite3", dir=destination.parent)
    os.close(descriptor)
    counts = {name: 0 for name in METRICS}
    try:
        with closing(sqlite3.connect(temporary)) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.executescript(SCHEMA)
            users = set(profiles) | {r["用户ID"] for r in records}
            connection.executemany(
                "INSERT INTO users VALUES (?, ?)",
                [(user, json.dumps(profiles.get(user, {}), ensure_ascii=False)) for user in sorted(users)],
            )
            for record in records:
                metrics = extract_metrics(record)
                for name, value in metrics.items():
                    counts[name] += value is not None
                connection.execute(
                    "INSERT INTO usage_monthly VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (record["用户ID"], record["时间"], *metrics.values(), json.dumps(record, ensure_ascii=False)),
                )
            metadata = {"fingerprint": fingerprint, "schema_version": SCHEMA_VERSION, "parser_version": PARSER_VERSION}
            connection.executemany("INSERT INTO metadata VALUES (?, ?)", metadata.items())
            connection.commit()
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return {**metadata, "records": len(records), "users": len(users), "metric_counts": counts}


@contextmanager
def readonly_connection(path: Path):
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
    finally:
        connection.close()
