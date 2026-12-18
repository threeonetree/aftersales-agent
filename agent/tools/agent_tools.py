"""LangGraph tools for the robot after-sales agent."""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from contextvars import ContextVar, Token
from datetime import datetime

from langchain_core.tools import tool

from rag.rag_service import RagSummerizeService
from services.user_data_service import UserDataService
from services.weather_service import WeatherService, WeatherServiceError
from utils.config_handler import agent_conf
from utils.path_tool import get_abs_path
from agent.tool_context import profile_city_result
from utils.model_errors import redact_diagnostics


rag = RagSummerizeService()
current_user_id: ContextVar[str] = ContextVar("current_user_id", default="1001")
requested_usage_month: ContextVar[str | None] = ContextVar(
    "requested_usage_month", default=None
)
user_data = UserDataService(
    profiles_path=get_abs_path(agent_conf["user_profiles_path"]),
    records_path=get_abs_path(agent_conf["external_data_path"]),
    database_path=get_abs_path(agent_conf.get("usage_database_path", "data/runtime/usage.sqlite3")),
)
weather = WeatherService(timeout_seconds=float(agent_conf.get("weather_timeout_seconds", 8)))


def set_current_user_id(user_id: str) -> None:
    """Bind the Streamlit-selected user to the current execution context."""
    current_user_id.set(str(user_id))


def bind_requested_usage_month(month: str | None) -> Token:
    """Limit report tools to the month approved by the deterministic router."""
    return requested_usage_month.set(month)


def reset_requested_usage_month(token: Token) -> None:
    requested_usage_month.reset(token)


@contextmanager
def execution_context(user_id: str, month: str | None):
    """Bind identity and approved report month for this run, including tools."""
    user_token = current_user_id.set(str(user_id))
    month_token = bind_requested_usage_month(month)
    try:
        yield
    finally:
        reset_requested_usage_month(month_token)
        current_user_id.reset(user_token)


def _json(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, default=str)


@tool(description="Search the robot knowledge base for troubleshooting, maintenance, and product guidance.")
def rag_summarize(query: str) -> str:
    try:
        return rag.rag_summarize(query)
    except Exception as error:
        # The knowledge service is an external boundary. Keep its failure as a
        # tool result so an optional lookup cannot discard an already-read report.
        logging.getLogger(__name__).warning("Knowledge tool failed: %s: %s",
                                          type(error).__name__, redact_diagnostics(str(error))[:600])
        return _json({"available": False,
                      "error": "Knowledge lookup failed. Do not add maintenance or repair steps without evidence."})


@tool(description="Get live weather for a city from the free Open-Meteo public API. Use the city name as input.")
def get_weather(city: str) -> str:
    try:
        return _json({"available": True, **weather.get_current_weather(city).as_dict()})
    except WeatherServiceError as error:
        return _json({"available": False, "city": city, "error": str(error)})


@tool(description="Read the city saved in the current user's profile. This is NOT GPS or real-time location and cannot confirm where the user is now. Explicitly attribute this city to the user profile, including when using it for weather.")
def get_user_location() -> str:
    user_id = current_user_id.get()
    city = user_data.get_city(user_id)
    return _json(profile_city_result(user_id, city))


@tool(description="Get the current user's ID for account-specific requests.")
def get_user_id() -> str:
    return current_user_id.get()


@tool(description="Get the current calendar month in YYYY-MM format.")
def get_current_month() -> str:
    return datetime.now().strftime("%Y-%m")


@tool(description="Fetch a user's robot usage record for a YYYY-MM month. Returns structured data or an explicit no-record result.")
def fetch_external_data(user_id: str, month: str) -> str:
    try:
        allowed_month = requested_usage_month.get()
        if (
            allowed_month is None
            or month != allowed_month
            or str(user_id) != current_user_id.get()
        ):
            return _json(
                {
                    "found": False,
                    "user_id": user_id,
                    "month": month,
                    "error": "Only the selected user's approved report month can be queried. Ask for one month if none is approved.",
                    "allowed_month": allowed_month,
                }
            )
        record = user_data.get_usage_record(user_id, month)
        if record:
            return _json({"found": True, "user_id": user_id, "month": month, "record": record})
        return _json(
            {
                "found": False,
                "user_id": user_id,
                "month": month,
                "available_months": user_data.available_months(user_id),
            }
        )
    except (FileNotFoundError, ValueError) as error:
        return _json({"found": False, "user_id": user_id, "month": month, "error": str(error)})


@tool(description="Prepare report-generation context before fetching user usage data. Use only for a personal usage report.")
def fill_context_for_report() -> str:
    if requested_usage_month.get() is None:
        return "Report context is unavailable. Ask the user to request a report for one month."
    return "Report context is ready."
