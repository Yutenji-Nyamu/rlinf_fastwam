"""Overlap one CPU KV gather with the current GPU microbatch. No speculative model calls."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import time
import numpy as np


class Ahead:
    def __init__(self, cache, slots, draws, rank, start, end, report):
        self.cache = cache
        self.bank = cache.bank.banks[0]
        self.slots = slots
        self.draws = draws.reshape(-1, 32)[:, rank::2]
        self.at, self.end = start * 2, end * 2
        self.first = self.at
        self.report = report
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='kv185')
        self.pending = None
        self.enabled = True
        self.hits = self.checked = 0
        self.wait = 0.

    def copy(self, dst, ids):
        import torch
        rows = dst.view(torch.uint16).numpy()
        for j, slot in enumerate(ids):
            np.copyto(rows[j], self.bank.view[slot])
        return dst

    def consume(self, keys, stage):
        # Called only after the original lock, token/mask digests and missing checks.
        # The normal all-rank warm vote and the actual H2D operation are unchanged.
        if not self.enabled:
            return False
        try:
            import torch
            at = self.at
            actual = [key[0] for key in keys]
            if at >= self.end or not np.array_equal(self.draws[at], actual):
                raise ValueError('draw order')
            current = self.pending
            self.at += 1
            self.pending = None
            if self.at < self.end:
                ids = self.slots[self.draws[self.at]]
                if int(ids.min()) < 0 or int(ids.max()) >= self.bank.total:
                    raise ValueError('unmapped row')
                # Fresh pinned storage. Never overwrite a stage used by an in-flight H2D.
                buf = torch.empty_like(stage, device='cpu', pin_memory=True)
                self.pending = self.pool.submit(self.copy, buf, ids)
            if current is None:
                return False
            t = time.perf_counter()
            buf = current.result()
            self.wait += time.perf_counter() - t
            if at - self.first <= 3:
                values = buf.view(torch.uint16).numpy()
                if not all(np.array_equal(values[j], self.bank.view[slot])
                           for j, slot in enumerate(self.slots[actual])):
                    raise ValueError('KV mismatch')
                self.checked += 1
            self.hits += 1
            if self.at == self.end or self.at % 200 == 0 or self.hits == 3:
                self.write()
            self.cache.stage = buf
            return True
        except Exception as exc:
            self.enabled = False
            try:
                self.write(type(exc).__name__ + ': ' + str(exc)[:140])
            except OSError:
                pass
            return False

    def write(self, error=None):
        tmp = self.report.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(hits=self.hits, checked=self.checked,
            step=self.at // 2, wait_seconds=self.wait, error=error)))
        tmp.replace(self.report)


def attach(worker, prefix, slots, folder):
    if worker.cfg.actor.get('fill159', False):
        return
    is_trial = worker.job117.name == 'probe152'
    marker = folder / ('candidate185.json' if is_trial else 'adopt185.json')
    if not marker.is_file():
        return
    try:
        import hashlib
        rec = json.loads(marker.read_bytes())
        if not rec.get('approved') or rec['sha'] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
            return
        root = Path(worker.cfg.actor.map159).parents[2]
        draws = np.load(root / 'draws64.npy', mmap_mode='r')
        if not is_trial and prefix.bank.banks[0].initial != prefix.bank.banks[0].total:
            return
        prefix.bank.ahead = Ahead(prefix, slots, draws, worker._rank,
            worker.step117, int(worker.cfg.runner.max_steps),
            worker.job117 / f'ahead185-{worker._rank}.json')
    except Exception as exc:
        print('GAR185 original gather:', repr(exc), flush=True)
