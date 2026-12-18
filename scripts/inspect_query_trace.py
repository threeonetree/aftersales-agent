"""Find SQL evidence using a full trace ID or the customer's 12-character error ID."""

import argparse
import json
from pathlib import Path
import re

from utils.path_tool import get_abs_path


def find_trace(reference, root):
    if not re.fullmatch(r"[0-9a-f]{12}|[0-9a-f]{32}", reference):
        raise ValueError("Use a 12-character problem ID or 32-character trace ID")
    matches = list(Path(root).glob(f"*/{reference}*.jsonl"))
    if len(matches) != 1:
        raise ValueError(f"Expected one matching trace, found {len(matches)}")
    events = [json.loads(line) for line in matches[0].read_text(encoding="utf-8").splitlines()]
    return {"path": str(matches[0]), "complete": bool(events and events[-1]["event"] == "request_finished"),
            "events": events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("--root", default=get_abs_path("logs/sql"))
    args = parser.parse_args()
    try:
        print(json.dumps(find_trace(args.reference, args.root), ensure_ascii=False, indent=2))
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
