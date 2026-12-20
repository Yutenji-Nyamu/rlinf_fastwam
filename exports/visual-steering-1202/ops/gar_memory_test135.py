"""Small read-only paired test in real simulation and queue runtimes. No CUDA contexts."""
import concurrent.futures
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


def worker(card, field, repeats):
    import gar_memory135 as memory
    rows = []
    for i in range(repeats):
        start = time.perf_counter()
        a = memory.read_mib(card, field)
        middle = time.perf_counter()
        b = memory.cli(card, field)
        second = time.perf_counter()
        c = memory.read_mib(card, field)
        end = time.perf_counter()
        rows.append([a, b, c, middle-start, second-middle, end-second])
    print(json.dumps(rows))


def test_guards():
    import gar_memory135 as m
    from unittest.mock import patch
    def check():
        return m.live(5, "free", 8000) < 8000
    for n in (0, 7998, 7999, 8000, 8001, 8002, 75000):
        with patch.object(m, "read_mib", return_value=n), patch.object(m, "cli", return_value=n) as fallback:
            assert check() == (n < 8000)
            assert fallback.call_count == int(abs(n-8000) <= 1)
    with patch.object(m, "read_mib", side_effect=ValueError), patch.object(m, "cli", return_value=7999):
        assert check()
    with patch.object(m, "read_mib", return_value=8000), patch.object(m, "cli", return_value=7999):
        assert check()
    with patch.object(m, "read_mib", return_value=7999), patch.object(m, "cli", return_value=8000):
        assert not check()
    m._stats.clear()


def benchmark():
    import size_runtime as sr
    import size_experiment_queue as q

    def task(spec):
        card, field, count = spec
        sim = field == "free"
        exe, env = (sr.AP, sr.environment(card)) if sim else (q.PY, dict(os.environ))
        result = subprocess.check_output([exe, "-Bu", str(Path(__file__).resolve()), str(card), field, str(count)],
                                        env=env, cwd=sr.B / "rpent", timeout=65, text=True)
        return json.loads(result.strip().splitlines()[-1])

    test_guards()
    pairs = []
    for name, jobs in [("scene", [(c, "free", 4) for c in (5, 6)] * 4),
                       ("monitor", [(c, "used", 6) for c in (5, 6)])]:
        with concurrent.futures.ThreadPoolExecutor(len(jobs)) as pool:
            lanes = list(pool.map(task, jobs))
        rows = [r for lane in lanes for r in lane]
        stable = [r for r in rows if r[0] == r[2]]
        pairs.append(dict(name=name, processes=len(lanes), samples=len(rows),
                          stable=len(stable), equal=sum(x[0] == x[1] for x in stable),
                          cli_ms=round(1000*statistics.median(r[4] for r in rows), 4),
                          cold_ms=round(1000*statistics.median(a[0][3] for a in lanes), 4),
                          warm_ms=round(1000*statistics.median(r[5] for r in rows), 5)))
        for r in rows:
            if r[0] == r[2] and r[0] != r[1]:
                print("Check values", name, r[:3])
    print(json.dumps(pairs))
    assert all(p["equal"] == p["stable"] and p["stable"] >= p["samples"] / 2 for p in pairs)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        benchmark()
    else:
        worker(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
