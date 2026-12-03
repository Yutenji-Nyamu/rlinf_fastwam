"""Patch only the downloaded pair owner's wait function; dry-run by default."""
from __future__ import annotations

import argparse
import difflib
import hashlib
from pathlib import Path


SOURCE_SHA256 = "31ab2761eba7b5f81afea9cfabfac9ecb1f45827db6652949b2831d132776b7a"

OLD = '''    def wait(p, seconds):
        try:
            code = p.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            who = next(w for c, w in children if c is p)
            exact_signal(who, signal.SIGTERM)
            p.wait(timeout=180)
            raise TimeoutError(f"Child {p.pid} exceeded {seconds}s")
        if code:
            raise RuntimeError(f"Child {p.pid} exited {code}; see its log")
'''

NEW = '''    def wait(p, seconds):
        try:
            if not native or p in native:
                code = p.wait(timeout=seconds)
            else:
                deadline = None if seconds is None else time.monotonic() + seconds
                while True:
                    code = p.poll()
                    if code is not None:
                        break
                    # These are stable supervisors; their children may exit 75
                    # and restart normally between simulator waves.
                    for supervisor in native:
                        native_code = supervisor.poll()
                        if native_code is not None:
                            raise RuntimeError(
                                f"Native supervisor {supervisor.pid} exited {native_code} "
                                f"while child {p.pid} was running; see its log"
                            )
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        raise subprocess.TimeoutExpired(p.args, seconds)
                    try:
                        code = p.wait(timeout=5.0 if remaining is None else min(5.0, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        continue
        except subprocess.TimeoutExpired:
            who = next(w for c, w in children if c is p)
            exact_signal(who, signal.SIGTERM)
            p.wait(timeout=180)
            raise TimeoutError(f"Child {p.pid} exceeded {seconds}s")
        if code:
            raise RuntimeError(f"Child {p.pid} exited {code}; see its log")
'''


def sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def patched_source(original: bytes) -> bytes:
    text = original.decode("utf-8")
    if text.count(NEW) == 1:
        restored = text.replace(NEW, OLD, 1).encode("utf-8")
        if sha256(restored) == SOURCE_SHA256:
            return original
    if sha256(original) != SOURCE_SHA256:
        raise ValueError(f"Unexpected pair owner source SHA256: {sha256(original)}")
    if text.count(OLD) != 1:
        raise ValueError("Expected exactly one original wait function")
    return text.replace(OLD, NEW, 1).encode("utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    original = args.source.read_bytes()
    patched = patched_source(original)
    print(f"before_sha256={sha256(original)}")
    print(f"after_sha256={sha256(patched)}")
    print("".join(difflib.unified_diff(
        original.decode("utf-8").splitlines(keepends=True),
        patched.decode("utf-8").splitlines(keepends=True),
        fromfile=str(args.source), tofile=str(args.source),
    )), end="")
    if args.apply and original != patched:
        # Keep the existing file's permissions; no process is started or stopped.
        args.source.write_bytes(patched)
        print("applied: wait function only; effective for a new owner process")
    elif original == patched:
        print("already applied")
    else:
        print("dry run; source unchanged")


if __name__ == "__main__":
    main()
