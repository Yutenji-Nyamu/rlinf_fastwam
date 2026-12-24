"""Retain references, never copy the live feature bank. Release before a normal rotation."""
import contextlib
import json
import os
from pathlib import Path
import time
import fcntl
from switch155 import G, read, write

R = G / "handoff166"
W = G / "handoff159"
Z = G / "handoff163"
KEYS = ("features", "ready", "data", "index")

def memory():
    info = {s.split(':')[0]: int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines()}
    return {k: round(info[k]/2**20, 2) for k in ('MemAvailable', 'Shmem', 'AnonPages', 'SwapFree')}

def owner(pid):
    proc = Path('/proc', str(pid))
    try:
        return proc.stat().st_uid == os.getuid() and os.fsencode(G / 'review146/front163.py') in (proc/'cmdline').read_bytes().split(b'\0')
    except OSError:
        return False

@contextlib.contextmanager
def borrow(x, folder):
    spec = read(folder/'map.json')
    if not all(x[k] == spec[k] for k in ('batch','part','slots','sha','source')) or spec['source'] != 'pixels':
        raise ValueError('incompatible bank')
    y = dict(x, pid=os.getpid())
    with contextlib.ExitStack() as stack:
        for key in KEYS:
            path, dev, ino, size = x[key]
            if not path.startswith(f"/proc/{x['pid']}/fd/") or not Path(path).name.isdecimal():
                raise ValueError('unexpected descriptor')
            f = stack.enter_context(open(path, 'r+b', buffering=0))
            s = os.fstat(f.fileno())
            if (s.st_uid,s.st_dev,s.st_ino,s.st_size) != (os.getuid(),dev,ino,size):
                raise ValueError('different inode')
            if key == 'ready' and f.read() != b'\1' * (3*x['slots']):
                raise ValueError('visual bank incomplete')
            if key == 'index' and f.read()[::33] != b'\1' * x['slots']:
                raise ValueError('prefix bank incomplete')
            y[key] = [f'/proc/{os.getpid()}/fd/{f.fileno()}',dev,ino,size]
        yield y

def keep(step, stop, free):
    return free >= 96 and step < stop - 500

def monitor():
    saved = read(Z/'saved.json')
    pid = saved['controller']
    assert owner(pid)
    with (R/'hold.lock').open('a') as lock, contextlib.ExitStack() as stack:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        last, pinned = 0, None
        try:
            while owner(pid) and not (Z/'159-done.json').exists():
                current = read(W/'running.json')
                if current['stage']=='gar159_evaluate' or current['pid'] != pid:
                    break
                mem = memory()
                now = time.time()
                step = 0
                part = current.get('part')
                if current['stage']=='gar159_train':
                    j = Path(current['directory'])
                    step = read(j/'retention118.json')['latest']
                    valid = keep(step,current['segment_end'],mem['MemAvailable'])
                else:
                    valid = False
                if (Z/'159-error.json').exists():
                    valid = valid and now - (Z/'159-error.json').stat().st_mtime < 150 and not (R/'claimed.json').exists()
                    if not valid:
                        break
                if pinned is not None and (not valid or pinned['part'] != part):
                    stack.close()
                    pinned = None
                    write(R/'hold.json',dict(held=False, time=now))
                if valid and pinned is None:
                    h = W/'active'/f'32-{part}'
                    try:
                        pinned = stack.enter_context(borrow(read(h/'lease.json'),h))
                        write(R/'hold.json',dict(held=True,time=now,source=pid,lease=pinned))
                    except (OSError,ValueError):
                        pass
                if now-last >= 60:
                    with (R/'host.jsonl').open('a') as f:
                        print(json.dumps(dict(time=now,part=part,save=step,pinned=pinned is not None,**mem)),file=f)
                    last=now
                time.sleep(3)
        finally:
            write(R/'hold.json',dict(held=False,time=time.time()))
if __name__=='__main__':
    monitor()
