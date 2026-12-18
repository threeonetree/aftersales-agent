"""Local data adapters for the demo user and robot usage data."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any

from services.usage_database import import_usage_database, readonly_connection, source_data


USER_ID_FIELD = "\u7528\u6237ID"
MONTH_FIELD = "\u65f6\u95f4"


class UserDataService:
    """Read user profiles and usage records without embedding demo data in tools."""

    def __init__(self, profiles_path: str | Path, records_path: str | Path, database_path=None):
        self.profiles_path = Path(profiles_path)
        self.records_path = Path(records_path)
        self.database_path = Path(database_path) if database_path else self.records_path.parent / "runtime" / "usage.sqlite3"
        self._database_lock = threading.RLock()
        self._signature = None

    def ensure_database(self) -> Path:
        with self._database_lock:
            paths = (self.records_path, self.profiles_path)
            signature = tuple((p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None for p in paths)
            if signature == self._signature and self.database_path.exists():
                return self.database_path
            fingerprint, _, _ = source_data(self.profiles_path, self.records_path)
            existing = None
            if self.database_path.exists():
                with readonly_connection(self.database_path) as connection:
                    existing = connection.execute("SELECT value FROM metadata WHERE key = 'fingerprint'").fetchone()
            if existing is None or existing[0] != fingerprint:
                import_usage_database(self.profiles_path, self.records_path, self.database_path)
            self._signature = signature
            return self.database_path

    def monthly_rows(self, user_id: str) -> tuple[list[dict], dict]:
        """Only trusted code reads the persistent database; SQL receives a user snapshot."""
        with readonly_connection(self.ensure_database()) as connection:
            rows = connection.execute(
                "SELECT * FROM usage_monthly WHERE user_id = ? ORDER BY month", (str(user_id),)
            ).fetchall()
            metadata = dict(connection.execute("SELECT key, value FROM metadata").fetchall())
        return [dict(row) for row in rows], metadata

    def get_profile(self, user_id: str) -> dict[str, Any] | None:
        if not self.profiles_path.exists():
            return None

        with self.profiles_path.open("r", encoding="utf-8") as file:
            profiles = json.load(file)
        profile = profiles.get(str(user_id))
        return profile if isinstance(profile, dict) else None

    def get_city(self, user_id: str) -> str | None:
        profile = self.get_profile(user_id)
        city = profile.get("city") if profile else None
        return city if isinstance(city, str) and city.strip() else None

    def get_usage_record(self, user_id: str, month: str) -> dict[str, Any] | None:
        with readonly_connection(self.ensure_database()) as connection:
            row = connection.execute(
                "SELECT raw_json FROM usage_monthly WHERE user_id = ? AND month = ?", (str(user_id), month)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def available_months(self, user_id: str) -> list[str]:
        with readonly_connection(self.ensure_database()) as connection:
            rows = connection.execute(
                "SELECT month FROM usage_monthly WHERE user_id = ? ORDER BY month", (str(user_id),)
            ).fetchall()
        return [row[0] for row in rows]
