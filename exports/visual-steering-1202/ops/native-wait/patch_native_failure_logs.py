"""Archive only this supervisor's known logs before an abnormal child exit."""
from __future__ import annotations

import argparse
import difflib
import hashlib
from pathlib import Path


SOURCE_SHA256 = "e3f48d08a4fb11434831ee98366cf48df8d81bb327a96bfecdc4860f2486e8b9"
IMPORT_OLD = "import signal\n"
IMPORT_NEW = "import json\nimport shutil\nimport signal\nimport time\n"
CALL_OLD = "            code = child.wait()\n"
CALL_NEW = CALL_OLD + "            archive_native_failure_logs(directory, gpu, generation, code)\n"
HELPER = '''def archive_native_failure_logs(directory, gpu, generation, code):
    if code in (0, 75):
        return
    def report(message):
        try:
            print(message, file=sys.stderr, flush=True)
        except OSError:
            pass
    try:
        stamp = time.time_ns()
        paths = [directory / f"native-g{gpu}.log"]
        try:
            cfg = json.loads((directory / f"native-g{gpu}.json").read_text())
            output = Path(cfg["output"])
            for mode, suffix in (("train", "p"), ("eval", "eval-p")):
                for index in range(int(cfg.get(f"{mode}_sim_processes", 1))):
                    paths.append(output.with_name(f"{output.name}-{suffix}{index}") / "simulator.log")
        except (OSError, ValueError, KeyError, TypeError) as error:
            report(f"Native failure log config unavailable: {error}")
        for source in paths:
            try:
                if source.is_file():
                    target = source.with_name(
                        f"{source.stem}.failed-{stamp}-generation{generation}{source.suffix}"
                    )
                    shutil.copyfile(source, target)
            except OSError as error:
                report(f"Native failure log copy failed for {source}: {error}")
    except Exception as error:
        # Diagnostic I/O must preserve the original child's exit status.
        report(f"Native failure log archive failed: {error}")


'''


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def patched_source(original: bytes) -> bytes:
    text = original.decode("utf-8")
    if HELPER in text and CALL_NEW in text:
        restored = text.replace(HELPER, "", 1).replace(CALL_NEW, CALL_OLD, 1)
        restored = restored.replace(IMPORT_NEW, IMPORT_OLD, 1)
        if sha256(restored.encode("utf-8")) == SOURCE_SHA256:
            return original
    if sha256(original) != SOURCE_SHA256:
        raise ValueError(f"Unexpected native supervisor SHA256: {sha256(original)}")
    assert text.count(IMPORT_OLD) == text.count(CALL_OLD) == text.count("def main():\n") == 1
    text = text.replace(IMPORT_OLD, IMPORT_NEW, 1)
    text = text.replace("def main():\n", HELPER + "def main():\n", 1)
    return text.replace(CALL_OLD, CALL_NEW, 1).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    original = args.source.read_bytes()
    patched = patched_source(original)
    print(f"before_sha256={sha256(original)}")
    print(f"after_sha256={sha256(patched)}")
    print("".join(difflib.unified_diff(
        original.decode().splitlines(keepends=True), patched.decode().splitlines(keepends=True),
        fromfile=str(args.source), tofile=str(args.source),
    )), end="")
    if args.apply and original != patched:
        args.source.write_bytes(patched)
        print("applied: abnormal-exit log copies only; effective for a new supervisor")
    elif original == patched:
        print("already applied")
    else:
        print("dry run; source unchanged")


if __name__ == "__main__":
    main()
