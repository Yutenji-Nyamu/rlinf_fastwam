"""Run with the private 165-row CSV as the sole argument. No filesystem removals."""
import csv, hashlib, io, json, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

if sys.platform == 'win32':
    sys.modules['fcntl'] = MagicMock()
import coldguard182 as guard


def inventory(source):
    with source.open(encoding='utf-8-sig') as f:
        rows = [dict(folder=r['组'], name=r['文件'], size=int(r['字节数']),
                     sha256=r['上传回执SHA256'], blocks=round(float(r['实占GiB']) * 2**21))
                for r in csv.DictReader(f)]
    def load():
        data = json.dumps(rows).encode()
        with patch.object(Path, 'read_bytes', return_value=data):
            return guard.load(hashlib.sha256(data).hexdigest())
    valid = load()
    assert len(valid) == 33 and {r['folder'] for r in valid} == set(guard.EVAL)
    next(r for r in rows if r['folder'] in guard.EVAL)['sha256'] = 'bad'
    try:
        load()
    except ValueError:
        return valid
    raise AssertionError('tampered receipt allowed')


def thresholds(rows):
    for start, enabled in [(1, True), (150, True), (0, False), (0.95, True), (0, True)]:
        used, amount = [], [int(start * guard.LOW)]
        def simulate(row, still):
            assert still() and row['folder'] in guard.EVAL
            used.append(row['name'])
            amount[0] += row['blocks'] * 512
            return True
        with patch.object(guard, 'armed', return_value=enabled), patch.object(
                guard, 'free', side_effect=lambda: amount[0]), patch.object(guard, 'release', simulate):
            guard.service(rows, None)
        if start >= 1 or not enabled:
            assert not used
        else:
            assert used and len(used) == len(set(used))
            assert guard.TARGET <= amount[0] < guard.TARGET + max(r['blocks'] for r in rows) * 512
            print('simulated GiB', start, round(amount[0] / guard.LOW, 3), 'files', len(used))


def checks():
    # Entire operation is in memory. Simulate both the inode check and Linux file lease.
    group = dict(root='/mock/file.zip')
    r = dict(name='file.zip', sha256=hashlib.sha256(b'valid').hexdigest(), dev=1, ino=2)
    stamp = SimpleNamespace(st_dev=1, st_ino=2, st_ctime_ns=3, st_nlink=1)
    for mode in ('occupied', 'changed', 'paused', 'lease lost', 'valid'):
        os = MagicMock()
        os.stat.return_value = os.fstat.return_value = stamp
        src = io.BytesIO(b'changed' if mode == 'changed' else b'valid')
        src.fileno = lambda: 4
        os.fdopen.return_value = src
        lock = MagicMock(F_WRLCK=1)
        lock.fcntl.return_value = int(mode != 'lease lost')
        calls = iter([True, True, mode != 'paused'])
        with patch.multiple(guard, os=os, fcntl=lock, LOG=MagicMock(), free=lambda:0,
                            inspect=lambda r:group), patch.object(guard.space, 'busy', return_value=(mode=='occupied')):
            try:
                guard.release(r, lambda: next(calls))
            except ValueError:
                assert mode in ('paused','lease lost')
            assert os.unlink.call_count == int(mode == 'valid')
    print('passed occupancy, content hash, pause, lease, exact receipt and disk threshold tests')


if __name__ == '__main__':
    thresholds(inventory(Path(sys.argv[1])))
    checks()
