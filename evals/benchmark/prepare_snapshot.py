"""Build a new immutable corpus snapshot; existing destinations are refused."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import yaml
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from evals.benchmark.assets import ROOT, fingerprint
from utils.query_trace import business_today


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def active_tools(registry_version="active-tools-v1"):
    """Read the actual registration list, without importing models or Chroma."""
    tree = ast.parse((ROOT / "agent/react_agent.py").read_text(encoding="utf-8"))
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name) and n.func.id == "create_react_agent")
    names = [n.id for n in next(k.value for k in call.keywords if k.arg == "tools").elts]
    definitions = ast.parse((ROOT / "agent/tools/agent_tools.py").read_text(encoding="utf-8"))
    functions = {n.name: n for n in definitions.body if isinstance(n, ast.FunctionDef)}
    tools = []
    for name in names:
        node = functions[name]
        properties = {arg.arg: {"type": "string"} for arg in node.args.args}
        if any(not isinstance(arg.annotation, ast.Name) or arg.annotation.id != "str" for arg in node.args.args):
            raise ValueError("Review new argument types before snapshotting tools")
        decorator = next(d for d in node.decorator_list if isinstance(d, ast.Call)
                         and isinstance(d.func, ast.Name) and d.func.id == "tool")
        description = next(k.value.value for k in decorator.keywords if k.arg == "description")
        tools.append({"type": "function", "function": {"name": name, "description": description,
                      "parameters": {"type": "object", "properties": properties,
                                     "required": list(properties), "additionalProperties": False}}})
    return {"version": registry_version, "tools": tools}


def build_snapshot(destination, fixtures_path, snapshot_id="knowledge-v1", registry_version="active-tools-v1"):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load((ROOT / "config/chroma.yml").read_text(encoding="utf-8"))
    splitter = RecursiveCharacterTextSplitter(chunk_size=config["chunk_size"], chunk_overlap=config["chunk_overlap"],
                                             separators=config["separators"], add_start_index=True)
    sources = sorted(p for p in (ROOT / "data").iterdir() if p.suffix in {".txt", ".pdf"})
    chunks = []
    for path in sources:
        documents = PyPDFLoader(str(path)).load() if path.suffix == ".pdf" else [
            Document(page_content=path.read_text(encoding="utf-8"))]
        source = path.relative_to(ROOT).as_posix()
        for doc in splitter.split_documents(documents):
            body = {"source": source, "page": doc.metadata.get("page"),
                    "start": doc.metadata["start_index"], "text": doc.page_content}
            identifier = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]
            chunks.append({"id": identifier, **body})
    (destination / "knowledge.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks), encoding="utf-8")
    write_json(destination / "tools.json", active_tools(registry_version))
    write_json(destination / "fixtures.json", json.loads(Path(fixtures_path).read_text(encoding="utf-8")))
    bindings = sources + [ROOT / p for p in (
        "config/chroma.yml", "agent/react_agent.py", "agent/tools/agent_tools.py", "agent/personal_data_route.py",
        "agent/tool_context.py",
        "prompts/main_prompt.txt", "prompts/report_prompt.txt", "prompts/rag_summarize.txt",
        "data/external/records.csv", "data/external/users.json", "rag/rag_service.py")]
    manifest = {"knowledge_snapshot": snapshot_id, "created_on": str(business_today()), "chunk_count": len(chunks),
                "hash_policy": "sha256-lf-text-v1",
                "chunking": {k: config[k] for k in ("chunk_size", "chunk_overlap", "separators")},
                "builder_versions": {p: version(p) for p in ("pypdf", "langchain-text-splitters", "langchain-community")},
                "source_hashes": {p.relative_to(ROOT).as_posix(): fingerprint(p) for p in bindings},
                "asset_hashes": {p.name: fingerprint(p) for p in destination.iterdir()}}
    write_json(destination / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--snapshot-id", default="knowledge-v1")
    parser.add_argument("--registry-version", default="active-tools-v1")
    args = parser.parse_args()
    manifest = build_snapshot(args.output, args.fixtures, args.snapshot_id, args.registry_version)
    print(json.dumps({"snapshot": str(args.output), "chunks": manifest["chunk_count"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
