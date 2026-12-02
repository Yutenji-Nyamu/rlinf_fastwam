"""CPU-only regression: an interrupted owner waits for its child cleanup."""
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
import time


def main():
    spec = importlib.util.spec_from_file_location('formal_hook', Path(__file__).with_name('formal_before_expo.py'))
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    with tempfile.TemporaryDirectory(prefix='visual-sft-hook-') as directory:
        base = Path(directory)
        (base / 'training').mkdir()
        (base / 'rlinf').mkdir()
        hook.BASE = base
        driver = base / 'fake_driver.py'
        driver.write_text('''import json,os,signal,sys,time
from pathlib import Path
p=Path(os.environ['SFT_RECEIPT_DIR']);p.mkdir(parents=True)
def stop(*_):raise SystemExit(143)
signal.signal(signal.SIGTERM,stop)
(p/'ready').write_text(str(os.getpid()))
try:
    if sys.argv[1]=='interrupt':time.sleep(30)
finally:
    signal.signal(signal.SIGTERM,signal.SIG_IGN)
    time.sleep(.2)
    (p/'cleaned').write_text('yes')
''')
        (base / 'training/launch_sft.sh').write_text('"$TEST_PYTHON" "$TEST_DRIVER" "$1"\n')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', TEST_PYTHON=sys.executable, TEST_DRIVER=str(driver))
        normal = base / 'normal'
        assert hook.launch('normal', env, normal, base / 'normal.log') == 0
        assert (normal / 'cleaned').is_file()

        interrupted = base / 'interrupted'
        previous = signal.getsignal(signal.SIGTERM)
        def stop(*_):
            raise SystemExit(143)
        signal.signal(signal.SIGTERM, stop)
        timer = threading.Timer(1.0, lambda: os.kill(os.getpid(), signal.SIGTERM))
        timer.start()
        try:
            hook.launch('interrupt', env, interrupted, base / 'interrupt.log')
            raise AssertionError('Expected owner interruption')
        except SystemExit as exc:
            assert exc.code == 143
        finally:
            timer.cancel()
            signal.signal(signal.SIGTERM, previous)
        assert (interrupted / 'ready').is_file()
        assert (interrupted / 'cleaned').is_file(), 'Owner exited before child cleanup'
        print(json.dumps({'normal_exit': True, 'term_waits_for_child_cleanup': True,
                          'real_queue_touched': False, 'ray_started': False}))


if __name__ == '__main__':
    main()
