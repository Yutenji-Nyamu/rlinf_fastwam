"""One CPU dependency wait, then invoke the existing full preparation command."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps({"event": "waiting_for_source_manifest", "manifest": str(args.manifest)}), flush=True)
    while True:
        if args.manifest.is_file():
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
            if manifest.get("complete") is True:
                if len(manifest["sources"]) != 50 or len(manifest["expected_tasks"]) != 50:
                    raise ValueError("Full preparation expects the 50-task source manifest")
                break
        time.sleep(30)
    command = [sys.executable, "-B", str(Path(__file__).with_name("robotwin50_pipeline.py")), "prepare",
               "--manifest", str(args.manifest), "--annotations", str(args.annotations),
               "--requests", str(args.requests)]
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": "full_prepare_start", "at": datetime.now(timezone.utc).isoformat(),
                                 "command": command}) + "\n")
        stream.flush()
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        stream.write(json.dumps({"event": "full_prepare_exit", "returncode": result.returncode,
                                 "at": datetime.now(timezone.utc).isoformat()}) + "\n")
    print(json.dumps({"event": "full_prepare_exit", "returncode": result.returncode, "log": str(args.log)}), flush=True)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
