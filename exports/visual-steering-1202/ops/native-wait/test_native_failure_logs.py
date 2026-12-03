"""Test the actual patched helper using temporary logs; no native/GPU process."""
from __future__ import annotations

import argparse
import ast
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest

from patch_native_failure_logs import patched_source


ARCHIVE_NODE = None


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "native-g5"
        (self.root / "native-g5.json").write_text(json.dumps({
            "output": str(self.output), "train_sim_processes": 4, "eval_sim_processes": 1,
        }))
        self.paths = [self.root / "native-g5.log"]
        for suffix in ("p0", "p1", "p2", "p3", "eval-p0"):
            path = self.root / f"native-g5-{suffix}" / "simulator.log"
            path.parent.mkdir()
            self.paths.append(path)
        for index, path in enumerate(self.paths):
            path.write_text(f"original log {index}")
        self.unrelated = self.root / "another-owner.log"
        self.unrelated.write_text("untouched")

    def bind(self, copyfile=shutil.copyfile):
        namespace = {
            "json": json, "Path": Path, "sys": sys,
            "time": SimpleNamespace(time_ns=lambda: 123456789),
            "shutil": SimpleNamespace(copyfile=copyfile),
        }
        module = ast.fix_missing_locations(ast.Module(body=[ARCHIVE_NODE], type_ignores=[]))
        exec(compile(module, "<patched-native-archive>", "exec"), namespace)
        return namespace["archive_native_failure_logs"]

    def target(self, source):
        return source.with_name(f"{source.stem}.failed-123456789-generation7{source.suffix}")

    def test_abnormal_exit_preserves_exact_known_logs(self):
        self.bind()(self.root, 5, 7, -11)
        for path in self.paths:
            self.assertEqual(self.target(path).read_bytes(), path.read_bytes())
        self.assertFalse(self.target(self.unrelated).exists())

    def test_zero_and_75_make_no_copies(self):
        copied = []
        archive = self.bind(lambda *args: copied.append(args))
        for code in (0, 75):
            archive(self.root, 5, 7, code)
        self.assertEqual(copied, [])
        self.assertFalse(any(self.target(path).exists() for path in self.paths))

    def test_copy_error_does_not_replace_original_exit_code(self):
        seen = []
        def denied_copy(source, target):
            seen.append(source)
            raise PermissionError("test denied")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            code = -11
            self.bind(denied_copy)(self.root, 5, 7, code)
            raise SystemExit(code)
        self.assertEqual(error.exception.code, -11)
        self.assertEqual(seen, self.paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    tree = ast.parse(patched_source(args.source.read_bytes()).decode("utf-8"))
    ARCHIVE_NODE = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "archive_native_failure_logs")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ArchiveTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
