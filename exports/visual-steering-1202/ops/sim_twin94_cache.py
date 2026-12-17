"""Isolated cabinet TE A/B. Default check uses archives only. No queue mutation."""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from sim_live79 import ROOT, JOBS, BANK, q, child, gpu_env, setting

TAG = 'cabinet-placement75-final-25000'
CARDS = (5, 6)


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def release_once(ctrl, mode):
    # The parent sends this request only once both first-wave groups have exited.
    import torch
    while not (ctrl/'ping').exists():
        time.sleep(.05)
    cuda = torch.cuda
    cuda.set_device(0)
    def snapshot():
        cuda.synchronize()
        return dict(allocated=cuda.memory_allocated(), reserved=cuda.memory_reserved(),
                    free=cuda.mem_get_info()[0], retries=cuda.memory_stats()['num_alloc_retries'])
    before = snapshot()
    start = time.monotonic()
    if mode == 'release':
        cuda.empty_cache()
    after = snapshot()
    save(ctrl/'report.json', dict(mode=mode, before=before, after=after,
                                 seconds=time.monotonic()-start,
                                 released_mib=(before['reserved']-after['reserved'])/2**20))


def serve():
    from threading import Thread
    from cabinet_policy73 import serve as fixed
    _, _, ctrl, mode, *args = sys.argv
    assert mode in ('control', 'release')
    sys.argv[1:] = args
    Thread(target=release_once, args=(Path(ctrl), mode), daemon=True).start()
    fixed(False)


def audit(folder):
    from sim_screen81 import location, SEEDS, batch_members, fingerprint, trace
    reference = location(TAG)
    members = batch_members(folder.glob('batches-g*.jsonl'))
    done = set()
    counts = []
    remaining = {c:sorted(folder.glob(f'wave-*-g{c}.json')) for c in CARDS}
    while len(done) < 192:
        assignment = q.distribute_wave([s for s in SEEDS if s not in done], [48,48])
        count = []
        for card, seeds in zip(CARDS, assignment, strict=True):
            if not seeds:
                continue
            r = q.read(remaining[card].pop(0))
            assert r['requested']==len(seeds) and not (r['code'] or r['invalid'] or r['stalled'])
            assert r['completed'] and set(r['completed']) <= set(seeds)
            done.update(r['completed'])
            count.append(len(r['completed']))
        counts.append(count)
    assert not any(remaining.values()) and done == set(SEEDS)
    mismatch = []
    wins = calls = 0
    for seed in SEEDS:
        win, _, requests = trace(folder/f'seed-{seed}', 'recenter')
        assert set(requests) <= members
        wins += win
        calls += len(requests)
        if fingerprint(folder, seed, '_all')['hash'] != fingerprint(reference, seed, '_all')['hash']:
            mismatch.append(seed)
    return dict(waves=counts, calls=calls, n=len(done), wins=wins, mismatch=mismatch)


def run(mode):
    from sim_screen81 import SEEDS
    assert mode in ('control', 'release')
    root = ROOT/f'te94-{mode}-{time.time_ns()}'
    folder = root/(TAG+BANK)/'formal/A'
    folder.mkdir(parents=True)
    controls = [root/str(card) for card in CARDS]
    ports = [53790+card for card in CARDS]
    assert not any(map(q.port_open, ports))
    print(root, flush=True)
    start = time.monotonic()
    reports = []
    with ExitStack() as stack, ThreadPoolExecutor(2) as pool:
        services = []
        for card, port, ctrl in zip(CARDS, ports, controls):
            ctrl.mkdir()
            cmd = [setting('--pi05-python'), '-Bu', str(Path(__file__).resolve()), 'serve', str(ctrl), mode,
                   '--model-path', str(JOBS/TAG), '--rlinf-repo', setting('--pi05-rlinf-repo'),
                   '--port', str(port), '--max-batch', '16', '--metrics', str(folder/f'batches-g{card}.jsonl')]
            log = ctrl/'policy.log'
            proc = child(stack, cmd, log, gpu_env(card))
            services.append((port, proc, log))
        q.wait_services(services)
        ready = time.monotonic()
        pending = list(SEEDS)
        while pending:
            assignments = q.distribute_wave(pending, [48,48])
            jobs = [pool.submit(q.wave, c, 'A', seeds, folder, JOBS/TAG, port, None)
                    for c, port, seeds in zip(CARDS, ports, assignments) if seeds]
            rows = [job.result() for job in jobs]
            assert all(r['completed'] and not (r['code'] or r['invalid'] or r['stalled']) for r in rows)
            reports.append(rows)
            pending = [s for s in pending if not (folder/f'seed-{s}/result.json').exists()]
            if len(reports)==1:
                for ctrl in controls:
                    (ctrl/'ping').touch()
                deadline = time.monotonic()+60
                while any(not (ctrl/'report.json').exists() for ctrl in controls):
                    if time.monotonic()>deadline or any(p.poll() is not None for _,p,_ in services):
                        raise RuntimeError('Policy cache sample missing. See per-card logs.')
                    time.sleep(.05)
        stop = time.monotonic()
    result = dict(mode=mode, load_s=ready-start, wave_wall_s=stop-ready, receipts=reports,
                  memory=[q.read(c/'report.json') for c in controls], audit=audit(folder))
    save(root/'result.json', result)
    print(result['audit'])
    assert not result['audit']['mismatch']


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv)>1 else 'check'
    if mode=='serve':
        serve()
    elif mode=='check':
        from sim_screen81 import location
        print(json.dumps(audit(location(TAG))))
    else:
        run(mode)
