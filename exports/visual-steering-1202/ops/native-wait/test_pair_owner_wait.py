"""CPU-only tests of the actual patched wait AST; no owner imports/processes/GPU."""
from __future__ import annotations

import argparse
import ast
import copy
from pathlib import Path
import signal
import subprocess
import types
import unittest
from unittest.mock import Mock

from patch_pair_owner_wait import patched_source


WAIT_NODE = None


class WaitTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.driver = Mock(pid=101, args=["formal-driver"])
        self.driver.poll.return_value = None
        self.supervisor = Mock(pid=201)
        self.supervisor.poll.return_value = None
        self.identity = {"pid": 101, "start": 123}
        self.signals = []

    def bind(self, native):
        namespace = {
            "native": native, "children": [(self.driver, self.identity)],
            "time": types.SimpleNamespace(monotonic=lambda: self.now),
            "subprocess": subprocess, "signal": signal,
            "exact_signal": self.send_signal,
        }
        module = ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(WAIT_NODE)], type_ignores=[]))
        exec(compile(module, "<actual-patched-pair-owner-wait>", "exec"), namespace)
        return namespace["wait"]

    def send_signal(self, who, signum):
        self.signals.append((who, signum))

    def time_out(self, timeout):
        self.now += timeout
        raise subprocess.TimeoutExpired(self.driver.args, timeout)

    def test_supervisor_exit_interrupts_indefinite_driver_wait(self):
        def one_wait(timeout):
            self.supervisor.poll.return_value = 1
            return self.time_out(timeout)
        self.driver.wait.side_effect = one_wait
        with self.assertRaisesRegex(RuntimeError, "Native supervisor 201 exited 1"):
            self.bind([self.supervisor])(self.driver, None)
        self.assertEqual(self.now, 5.0)
        self.assertEqual(self.signals, [])  # The existing owner's finally cleans up.

    def test_child_exit_75_does_not_fail_live_supervisor(self):
        child = Mock(returncode=75)
        self.supervisor.child = child
        calls = 0
        def replacement_then_completion(timeout):
            nonlocal calls
            calls += 1
            if calls == 1:
                # The existing supervisor handles its child's 75 and remains alive.
                self.supervisor.child = Mock(returncode=None)
                return self.time_out(timeout)
            return 0
        self.driver.wait.side_effect = replacement_then_completion
        self.bind([self.supervisor])(self.driver, None)
        self.assertEqual(calls, 2)
        child.poll.assert_not_called()
        self.assertEqual(self.signals, [])

    def test_normal_driver_completion(self):
        self.driver.wait.return_value = 0
        self.bind([self.supervisor])(self.driver, None)
        self.driver.wait.assert_called_once_with(timeout=5.0)
        self.assertEqual(self.signals, [])

    def test_original_timeout_terminates_exact_driver_and_waits_180(self):
        def timed_wait(timeout):
            if self.signals:
                self.assertEqual(timeout, 180)
                return -signal.SIGTERM
            return self.time_out(timeout)
        self.driver.wait.side_effect = timed_wait
        with self.assertRaisesRegex(TimeoutError, "Child 101 exceeded 12s"):
            self.bind([self.supervisor])(self.driver, 12)
        self.assertEqual(self.now, 12)
        self.assertEqual(self.signals, [(self.identity, signal.SIGTERM)])
        self.assertEqual([call.kwargs["timeout"] for call in self.driver.wait.call_args_list], [5.0, 5.0, 2.0, 180])

    def test_no_native_keeps_original_direct_wait(self):
        self.driver.wait.return_value = 0
        self.bind([])(self.driver, 900)
        self.driver.wait.assert_called_once_with(timeout=900)
        self.driver.poll.assert_not_called()

    def test_waiting_on_native_keeps_original_direct_wait(self):
        self.driver.wait.return_value = 0
        self.bind([self.driver, self.supervisor])(self.driver, 900)
        self.driver.wait.assert_called_once_with(timeout=900)
        self.supervisor.poll.assert_not_called()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    args = parser.parse_args()
    patched = patched_source(args.source.read_bytes())
    tree = ast.parse(patched.decode("utf-8"))
    main_node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    WAIT_NODE = next(node for node in main_node.body if isinstance(node, ast.FunctionDef) and node.name == "wait")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(WaitTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
