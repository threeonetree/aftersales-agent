"""Offline asset integrity, frozen chunks, registry and fixture validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from evals.benchmark.schema import Dataset


ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent / "assets"


def fingerprint(path):
    path = Path(path)
    content = path.read_bytes()
    if path.suffix.lower() in {".py", ".txt", ".json", ".jsonl", ".csv", ".yml", ".yaml", ".md"}:
        content = content.replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def normalize(text):
    return "".join(text.split()).lower()


def matches_evidence(chunk, evidence):
    return any(chunk["source"] == span.source and normalize(span.quote) in normalize(chunk["text"])
               for span in [evidence, *getattr(evidence, "alternatives", [])])


def load_assets(directory=ASSETS):
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    for name, expected in manifest["asset_hashes"].items():
        if Path(name).name != name or fingerprint(directory / name) != expected:
            raise ValueError(f"Frozen asset fingerprint mismatch: {name}")
    for name, expected in manifest["source_hashes"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or fingerprint(path) != expected:
            raise ValueError(f"Source drift: {name}; create a new reviewed snapshot")
    chunks = [json.loads(line) for line in (directory / "knowledge.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(chunks) != manifest["chunk_count"] or len({c["id"] for c in chunks}) != len(chunks):
        raise ValueError("Invalid frozen chunk count or duplicate IDs")
    registry = read_json(directory / "tools.json")
    fixtures = read_json(directory / "fixtures.json")
    names = [tool["function"]["name"] for tool in registry["tools"]]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate registered tools")
    for fixture in fixtures.values():
        for row in fixture.get("responses", []):
            if row["name"] not in names:
                raise ValueError("Fixture refers to an unregistered tool")
            schema = next(t["function"]["parameters"] for t in registry["tools"] if t["function"]["name"] == row["name"])
            fields = set(row.get("arguments", {})) | set(row.get("argument_patterns", {}))
            if fields != set(schema["required"]):
                raise ValueError("A fixture must match every required tool argument")
            for pattern in row.get("argument_patterns", {}).values():
                re.compile(pattern)
    return {"manifest": manifest, "chunks": chunks, "registry": registry, "fixtures": fixtures}


def load_dataset(path, assets):
    data = Dataset.model_validate(read_json(path))
    names = {t["function"]["name"] for t in assets["registry"]["tools"]}
    for case in data.cases:
        if case.environment.knowledge_snapshot != assets["manifest"]["knowledge_snapshot"]:
            raise ValueError(f"Wrong knowledge snapshot for {case.id}")
        if case.environment.tool_registry != assets["registry"]["version"]:
            raise ValueError(f"Wrong tool registry for {case.id}")
        if case.suite == "tools" and case.environment.fixture_id not in assets["fixtures"]:
            raise ValueError(f"Unknown fixture for {case.id}")
        if not {c.name for c in case.gold.required_calls} <= names or not set(case.gold.forbidden_tools) <= names:
            raise ValueError(f"Unknown tool in gold for {case.id}")
        for evidence in case.gold.evidence:
            for span in [evidence, *evidence.alternatives]:
                if not any(matches_evidence(chunk, span) for chunk in assets["chunks"]):
                    raise ValueError(f"Unverified source evidence in {case.id}: {span.quote}")
    return data
