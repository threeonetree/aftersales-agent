"""Shared tool-result semantics for the app and the evaluation adapter."""

import json


def profile_city_result(user_id, city):
    """A saved account preference is never evidence of real-time whereabouts."""
    result = {"available": bool(city), "user_id": str(user_id), "city": city or None,
              "source": "user_profile", "is_realtime": False}
    if not city:
        result["error"] = "No city is configured for this user"
    return result


def tool_source_guidance(messages):
    """Add source constraints only after this turn actually obtained the result."""
    for message in reversed(messages):
        if getattr(message, "type", None) == "human":
            break
        if getattr(message, "type", None) != "tool" or getattr(message, "name", None) != "get_user_location":
            continue
        try:
            value = json.loads(message.content)
        except (ValueError, TypeError):
            continue
        if isinstance(value, dict) and value.get("source") == "user_profile":
            return ("\n本轮城市工具返回的是用户资料中的城市，不是实时定位。"
                    "报告城市时必须明确资料来源；不能据此断言用户此刻实际所在城市。"
                    "若按此城市查询天气，答复需说明“按你资料中登记的城市查询”。"
                    "若资料没有城市，请用户提供城市，不得猜测。")
    return ""
