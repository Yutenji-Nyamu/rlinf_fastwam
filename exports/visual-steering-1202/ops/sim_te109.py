"""CPU ABBA in authentic drawer episodes, with recorded policy and camera packets."""
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time


def run_cpu():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert os.environ.get('VK_DRIVER_FILES') == '/dev/null'
    import sim_fan79 as fan
    from sim_cpu79 import attach
    scope = fan.setup(None)
    fan.install(scope)
    ctx = mp.get_context("fork")
    tag = 'fixed73-recenter-44500'
    seeds = [0, 8, 46, 53, 563, 929, 1008, 281]
    results = []
    original_save = fan.save
    original_attach = fan.attach

    def invoke(mode, directory):
        # fan.worker handles one episode at a time in its own subprocess.
        counter = None

        def hook(task, requested_mode, profile):
            nonlocal counter
            counter = attach(task, mode, False)
            return counter

        def save(path, row):
            row.update(forces=counter[0]['passive'], scores=counter[0]['scores'],
                       signature=counter[3].hexdigest())
            original_save(path, row)

        fan.attach = hook
        fan.save = save
        jobs = [ctx.Process(target=fan.worker, args=(i, directory, scope, tag, 'archive',
                                                    'http://127.0.0.1:1', seeds[i::2]))
                for i in (0, 1)]
        start = time.perf_counter()
        try:
            for job in jobs:
                job.start()
            for job in jobs:
                job.join()
            wall = time.perf_counter() - start
            for i, job in enumerate(jobs):
                if job.exitcode:
                    raise RuntimeError((directory/f'cpu-{i}.log').read_text(errors='replace')[-680:])
        finally:
            fan.save = original_save
            fan.attach = original_attach

        rows = [json.loads((directory/f'seed-{s}/performance.json').read_bytes()) for s in seeds]
        assert all(r['ticks'] == r['scores'] for r in rows)
        keys = ['seed', 'ticks', 'scores', 'won', 'steps', 'signature']
        digest = hashlib.sha256(json.dumps([[r[k] for k in keys] for r in rows]).encode()).hexdigest()
        return dict(mode=mode, seconds=round(wall, 3),
                    span=round(max(r['end'] for r in rows)-min(r['start'] for r in rows), 3),
                    execute_s=round(sum(r['end'] - r['ready'] for r in rows), 3),
                    episodes=len(rows), ticks=sum(r['ticks'] for r in rows),
                    forces=sum(r['forces'] for r in rows), actions=sum(r['steps'] for r in rows),
                    won=sum(r['won'] for r in rows), digest=digest)

    with tempfile.TemporaryDirectory(prefix='te109-', dir='/dev/shm') as work:
        for i, mode in enumerate(('original', 'paired', 'paired', 'original')):
            folder = Path(work)/str(i)
            folder.mkdir()
            results.append(invoke(mode, folder))
    assert len({r['digest'] for r in results}) == 1
    return results


if __name__ == '__main__':
    print(json.dumps(run_cpu()))
