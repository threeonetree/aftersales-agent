"""Opt-in evaluation clients; chat credentials never replace Embedding credentials."""

from dataclasses import dataclass, field
import math
import os
from urllib.parse import urlsplit

import yaml
from dotenv import load_dotenv

from evals.benchmark.assets import ROOT
from utils.model_errors import ModelConfigurationError, require_dashscope_api_key


CUSTOM_FIELDS = ("EVAL_API_KEY", "EVAL_BASE_URL", "EVAL_MODEL", "EVAL_API_PROTOCOL",
                 "EVAL_TEMPERATURE", "EVAL_MAX_OUTPUT_TOKENS", "EVAL_TOKEN_PARAMETER")


@dataclass(frozen=True)
class ChatSettings:
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    model: str
    protocol: str
    temperature: float | None
    max_output_tokens: int = 1600
    token_parameter: str = "max_completion_tokens"

    def public(self):
        extra = {"enable_thinking": False} if self.provider == "bailian" else {}
        if self.provider == "custom" and self.protocol == "chat_completions" and self.token_parameter == "max_tokens":
            extra = {"max_tokens": self.max_output_tokens}
        return {"provider": self.provider, "base_url": self.base_url, "model": self.model,
                "protocol": self.protocol, "temperature": self.temperature,
                "max_output_tokens": self.max_output_tokens, "http_retries": 0, "timeout_seconds": 60,
                "token_parameter": "max_output_tokens" if self.protocol == "responses" else self.token_parameter,
                "extra_body": extra}


def _base_url(value):
    try:
        parts = urlsplit(value)
        if (parts.scheme not in {"http", "https"} or not parts.hostname
                or parts.username is not None or parts.password is not None
                or parts.query or parts.fragment):
            raise ValueError
        parts.port  # Validate the port without echoing credential-bearing input.
    except ValueError:
        raise ModelConfigurationError("API base URL must be http(s), without credentials, query or fragment") from None
    value = value.rstrip("/")
    if value.endswith(("/chat/completions", "/responses", "/models")):
        raise ModelConfigurationError("Use the API base URL, not a full /chat/completions, /responses or /models URL")
    return value


def load_chat_settings(*, require_model=True):
    load_dotenv(ROOT / ".env", override=False)
    values = {name: os.getenv(name, "").strip() for name in CUSTOM_FIELDS}
    if any(values.values()):
        required = ["EVAL_API_KEY", "EVAL_BASE_URL"]
        if require_model:
            required += ["EVAL_MODEL", "EVAL_API_PROTOCOL"]
        missing = [name for name in required if not values[name] or values[name].startswith("replace-with-")]
        if missing:
            raise ModelConfigurationError("Missing custom evaluation settings: " + ", ".join(missing))
        protocol = values["EVAL_API_PROTOCOL"]
        if protocol and protocol not in {"chat_completions", "responses"}:
            raise ModelConfigurationError("EVAL_API_PROTOCOL must be chat_completions or responses")
        token_parameter = values["EVAL_TOKEN_PARAMETER"] or "max_completion_tokens"
        if token_parameter not in {"max_tokens", "max_completion_tokens"}:
            raise ModelConfigurationError("EVAL_TOKEN_PARAMETER must be max_tokens or max_completion_tokens")
        try:
            temperature = float(values["EVAL_TEMPERATURE"]) if values["EVAL_TEMPERATURE"] else None
            tokens = int(values["EVAL_MAX_OUTPUT_TOKENS"] or "1600")
            if temperature is not None and (not math.isfinite(temperature) or not 0 <= temperature <= 2):
                raise ValueError
            if not 1 <= tokens <= 32768:
                raise ValueError
        except ValueError:
            raise ModelConfigurationError("EVAL_TEMPERATURE must be 0..2; EVAL_MAX_OUTPUT_TOKENS must be 1..32768") from None
        return ChatSettings("custom", values["EVAL_API_KEY"], _base_url(values["EVAL_BASE_URL"]),
                            values["EVAL_MODEL"], protocol, temperature, tokens, token_parameter)
    config = yaml.safe_load((ROOT / "config/rag.yml").read_text(encoding="utf-8"))
    return ChatSettings("bailian", require_dashscope_api_key(),
                        _base_url(os.getenv("DASHSCOPE_BASE_URL", "").strip()
                                  or "https://dashscope.aliyuncs.com/compatible-mode/v1"),
                        config["chat_model_name"], "chat_completions", 0)


def chat_client(settings=None, *, http_client=None):
    from langchain_openai import ChatOpenAI
    settings = settings or load_chat_settings()
    if not settings.model or settings.protocol not in {"chat_completions", "responses"}:
        raise ModelConfigurationError("Generation requires EVAL_MODEL and EVAL_API_PROTOCOL")
    options = dict(model=settings.model, api_key=settings.api_key, base_url=settings.base_url,
                   use_responses_api=settings.protocol == "responses", output_version="v0",
                   temperature=settings.temperature, max_retries=0,
                   max_completion_tokens=settings.max_output_tokens, timeout=60)
    if settings.provider == "bailian":
        options["extra_body"] = {"enable_thinking": False}
    elif settings.protocol == "chat_completions" and settings.token_parameter == "max_tokens":
        # ChatOpenAI renames max_tokens; merge it at the SDK layer for providers
        # whose Chat API explicitly requires the older parameter instead.
        options["max_completion_tokens"] = None
        options["extra_body"] = {"max_tokens": settings.max_output_tokens}
    if settings.protocol == "responses":
        options["store"] = False
    if http_client is not None:
        options["http_client"] = http_client
    return ChatOpenAI(**options)


def embedding_client():
    from langchain_community.embeddings import DashScopeEmbeddings
    load_dotenv(ROOT / ".env", override=False)
    require_dashscope_api_key()
    config = yaml.safe_load((ROOT / "config/rag.yml").read_text(encoding="utf-8"))
    return DashScopeEmbeddings(model=config["embedding_model_name"])
