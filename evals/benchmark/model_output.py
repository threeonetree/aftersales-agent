"""Read visible answer text and reject truncated Chat/Responses results."""


def message_text(message):
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(block if isinstance(block, str) else block.get("text", "")
                       for block in content
                       if isinstance(block, str) or isinstance(block, dict)
                       and block.get("type") in {"text", "output_text"}
                       and isinstance(block.get("text"), str))
    return ""


def require_complete(message, label):
    metadata = getattr(message, "response_metadata", {})
    if metadata.get("finish_reason") == "length" or metadata.get("status") in {"incomplete", "failed", "cancelled"}:
        raise ValueError(f"{label} output was truncated or incomplete")
