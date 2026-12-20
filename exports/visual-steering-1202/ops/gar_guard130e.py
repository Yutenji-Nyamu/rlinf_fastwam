"""Own and retire one isolated short-test process group. Does not inspect other jobs."""
import os
import signal
import subprocess
import sys
import time


def bounded(argv, seconds):
    if not 0 < seconds <= 1200:
        raise ValueError("short-test time limit outside supported range")
    child = subprocess.Popen(argv, start_new_session=True, stdin=subprocess.DEVNULL)
    group = child.pid

    def interrupt(signum, frame):
        raise SystemExit(128 + signum)

    old = signal.signal(signal.SIGTERM, interrupt)
    try:
        return child.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        print("Isolated test timed out", flush=True)
        return 124
    finally:
        signal.signal(signal.SIGTERM, old)
        try:
            os.killpg(group, signal.SIGTERM)
            for _ in range(30):
                child.poll()
                os.killpg(group, 0)
                time.sleep(.1)
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait(timeout=5)


if __name__ == "__main__":
    # A minimal CPU-only teardown test. No other script is run.
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "own.pid"
        code = ("import os,sys,subprocess,time; "
                "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)']); "
                "open(sys.argv[1],'w').write(str(p.pid)); time.sleep(20)")
        assert bounded([sys.executable, "-c", code, str(path)], 1) == 124
        f = Path("/proc") / path.read_text() / "stat"
        assert not f.exists() or f.read_text().split(") ")[1].startswith("Z")
        assert bounded([sys.executable, "-c", "pass"], 2) == 0
        print("CPU dummy group retired. Exit codes 124 and 0.")
