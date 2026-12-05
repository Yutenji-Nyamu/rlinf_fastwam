"""Fetch pinned public task source and build a read-only AST inventory (no simulator)."""
from __future__ import annotations
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

REVISION = "c3ddfa8b97d5519efa828b075999bd0006778e5e"
BASE_URL = f"https://raw.githubusercontent.com/RoboTwin-Platform/RoboTwin/{REVISION}"


def fetch(path, cache):
    target = cache / path
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(urlopen(f"{BASE_URL}/{path}", timeout=45).read())
    return target.read_bytes()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    listing = fetch("task_config/_eval_step_limit.yml", args.cache).decode()
    task_names = [line.split(":")[0] for line in listing.splitlines() if line.strip() and not line.startswith("#")]
    if len(task_names) != 50 or len(set(task_names)) != 50:
        raise ValueError("Pinned task list must contain 50 distinct tasks")
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))["canonical"]["metadata"]
    def one_task(task):
        path = f"envs/{task}.py"
        blob = fetch(path, args.cache)
        source = blob.decode("utf-8")
        tree = ast.parse(source)
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == task)
        methods = []
        for method in cls.body:
            if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if method.name in {"setup_demo", "load_actors", "check_success", "get_info"}:
                continue
            calls = [{"line": node.lineno, "end_line": node.end_lineno,
                      "call": ast.get_source_segment(source, node)}
                     for node in ast.walk(method) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                     and node.func.value.id == "self"]
            methods.append({"name": method.name, "line": method.lineno, "end_line": method.end_lineno,
                            "calls": sorted(calls, key=lambda row: row["line"])})
        prefix = task.replace("_", "-") + "-aloha-"
        matches = [{"root": key.removesuffix("/meta/info.json"), **value}
                   for key, value in metadata.items() if key.split("/")[-3].startswith(prefix)]
        return {"task": task, "source_url": f"{BASE_URL}/{path}", "source_revision": REVISION,
                "source_sha256": hashlib.sha256(blob).hexdigest(), "source_methods": methods,
                "canonical": matches}
    with ThreadPoolExecutor(max_workers=8) as pool:
        tasks = list(pool.map(one_task, task_names))
    result = {"format": "robotwin50-source-inventory-v1", "verified_at": "2026-12-03",
              "task_list_url": f"{BASE_URL}/task_config/_eval_step_limit.yml",
              "source_revision": REVISION, "tasks": tasks}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"tasks": len(tasks), "named_canonical_tasks": sum(bool(t["canonical"]) for t in tasks),
                      "unmatched": [t["task"] for t in tasks if not t["canonical"]],
                      "output": str(args.output)}))


if __name__ == "__main__":
    main()
