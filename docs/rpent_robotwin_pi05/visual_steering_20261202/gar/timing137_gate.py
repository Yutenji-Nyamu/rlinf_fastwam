"""Isolated candidate for the optional scene probe. Running this file only uses CPU fakes."""
import json
import subprocess
import time


def free_mib(timeout):
    text = subprocess.check_output(
        ["nvidia-smi", "-i", "5,6", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        timeout=timeout, text=True)
    rows = [tuple(map(int, line.split(","))) for line in text.splitlines()]
    if len(rows) != 2 or any(len(r) != 2 for r in rows) or {r[0] for r in rows} != {5, 6}:
        raise ValueError("Expected a reading from each selected device")
    return [v for card, v in sorted(rows)]


def probe(eligible, launch, read=free_mib, clock=time.monotonic, sleep=time.sleep):
    """Use after gar_scene135 consumes its ticket. launch(seconds) wraps the unchanged bounded suite."""
    start = clock()
    samples = []
    result = dict(cards=[5, 6], samples=samples)
    while clock() - start < 20:
        if not eligible():
            return dict(result, skipped="stage changed")
        remaining = 20 - (clock() - start)
        if remaining <= 0:
            break
        try:
            free = read(min(12, remaining))
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return dict(result, skipped=type(exc).__name__)
        elapsed = clock() - start
        samples.append(dict(elapsed_s=round(elapsed, 3), free_mib=free))
        if elapsed >= 20:
            break
        if min(free) >= 60000:
            if not eligible():
                return dict(result, skipped="stage changed")
            seconds = int(390 - (clock() - start))
            return dict(result, seconds=seconds, code=launch(seconds))
        sleep(min(2, 20 - elapsed))
    return dict(result, skipped="devices still occupied")


def selftest():
    from unittest.mock import patch
    outcomes = []
    for case, expected in (("ready", 390), ("release", 384), ("busy", None),
                           ("changed", None), ("malformed", None), ("timeout", None)):
        now = [0]
        launches = []

        def fake_query(argv, timeout, text):
            assert argv[2] == "5,6" and timeout <= min(12, 20-now[0])
            if case == "timeout":
                now[0] += timeout
                raise subprocess.TimeoutExpired(argv, timeout)
            if case == "malformed":
                return "5, 60000\n5, 60000"
            busy = case == "busy" or case in ("release", "changed") and now[0] < 6
            return f"6, {59999 if busy else 60000}\n5, 60001"

        def wait(seconds):
            now[0] += seconds

        with patch.object(subprocess, "check_output", fake_query):
            result = probe(lambda: not (case == "changed" and now[0] >= 4),
                           lambda n: launches.append(n) or 0, clock=lambda: now[0], sleep=wait)
        assert launches == ([] if expected is None else [expected])
        assert now[0] <= 20 and sum(launches)+now[0] <= 390
        if case == "release":
            assert result["samples"][0]["free_mib"] == [60001, 59999]
            assert result["samples"][-1]["free_mib"] == [60001, 60000]
        outcomes.append(dict(case=case, waited_s=now[0], launched_s=launches,
                             skipped=result.get("skipped")))
    return outcomes


if __name__ == "__main__":
    print(json.dumps(selftest()))
