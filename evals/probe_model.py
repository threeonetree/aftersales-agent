"""Inspect evaluation settings, list model IDs, or explicitly send ONE text request."""

import argparse
import json

from langchain_core.messages import HumanMessage

from evals.benchmark.live_model import chat_client, load_chat_settings
from evals.benchmark.model_output import message_text, require_complete
from utils.model_errors import redact_diagnostics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--list-models", action="store_true", help="One authenticated GET /models; no text generation")
    action.add_argument("--send", action="store_true", help="One billable text request; no retry, tools, judge or Embedding")
    args = parser.parse_args(argv)
    result = {"action": "list_models" if args.list_models else "send_text" if args.send else "inspect",
              "generation_attempts": 0, "model_list_attempts": 0}
    try:
        settings = load_chat_settings(require_model=not args.list_models)
        result["config"] = settings.public()
        if args.list_models:
            from openai import OpenAI
            with OpenAI(api_key=settings.api_key, base_url=settings.base_url, max_retries=0, timeout=20) as client:
                result["model_list_attempts"] = 1
                page = client.models.list()  # No auto-pagination or fallback endpoint.
                result["model_ids"] = sorted({item.id for item in page.data})
        elif args.send:
            model = chat_client(settings)
            result["generation_attempts"] = 1
            message = model.invoke([HumanMessage(content="请只回复 OK。")])
            require_complete(message, "Probe")
            text = message_text(message)
            if not text.strip():
                raise ValueError("Endpoint returned no visible text")
            result.update(response=redact_diagnostics(text)[:500], usage_metadata=getattr(message, "usage_metadata", None),
                          response_model=message.response_metadata.get("model_name"))
        result["status"] = "ok"
        print(redact_diagnostics(json.dumps(result, ensure_ascii=False, indent=2)))
        return 0
    except Exception as error:
        result.update(status="failed", error_type=type(error).__name__, error=redact_diagnostics(str(error))[:1000])
        print(redact_diagnostics(json.dumps(result, ensure_ascii=False, indent=2)))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
