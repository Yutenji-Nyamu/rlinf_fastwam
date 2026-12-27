"""Emergency space only. Pin the 33 published evaluation ZIPs, never training data."""
from pathlib import Path
import fcntl, hashlib, json, os, shutil, signal, stat, sys, time
import space182 as space
from extra182 import current, require

A = space.A
DISK = Path('/data2')
ROOT = DISK / Path.home().name
LIST = A / 'cold-approved182.json'
LOG = A / 'cold-released182.jsonl'
LOW, TARGET = space.GIB, 3 * space.GIB
EVAL = ('gar173-eval', 'gar180-eval')
# Hash of the sorted (folder, name, byte count, anonymous read-back SHA256) tuples.
REVIEW = '5a37abfc1a20c1a9aca5cc3fa202fe51c68890eab88896fd77275d15b38bf6ec'


def load(digest):
    raw = LIST.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest)
    all_rows = json.loads(raw)
    rows = [r for r in all_rows if r['folder'] in EVAL]
    reviewed = sorted((r['folder'], r['name'], r['size'], r['sha256']) for r in rows)
    require(len(all_rows) == 165 and len(rows) == 33)
    require(hashlib.sha256(json.dumps(reviewed, separators=(',', ':')).encode()).hexdigest() == REVIEW)
    return rows


def inspect(r):
    require(r['folder'] in EVAL and Path(r['name']).name == r['name'] and r['name'].endswith('.zip'))
    p = ROOT / r['folder'] / r['name']
    require(p.resolve(strict=True) == p and stat.S_ISREG(p.lstat().st_mode))
    stamp = [r[k] for k in ('dev', 'ino', 'size', 'mtime_ns', 'blocks')]
    require(stamp[0] == DISK.stat().st_dev and space.identity(p) == stamp)
    return dict(root=str(p), files={p.name:stamp})


def free():
    return shutil.disk_usage(DISK).free


def armed(owner):
    return (current(owner) and not any((A / k).exists() for k in ('hold.pipeline','hold.train','hold.eval','pause'))
            and space.read(A / 'foreground.json')['name'] in
            {'learn_joint','score_joint','follow_joint','learn_single','score_single','follow_single'})


def release(r, still):
    group = inspect(r)
    p = Path(group['root'])
    if not still() or space.busy([group]):
        return False
    # A write lease fails if another user has the file open or mapped.
    # Hash read-only before taking the short exclusive lease.
    digest = hashlib.sha256()
    with os.fdopen(os.open(p, os.O_RDONLY | os.O_NOFOLLOW), 'rb') as src:
        start = os.fstat(src.fileno())
        require((start.st_dev, start.st_ino) == (r['dev'], r['ino']))
        for block in iter(lambda: src.read(4 << 20), b''):
            digest.update(block)
    if digest.hexdigest() != r['sha256'] or not still() or space.busy([group]):
        return False
    with LOG.open('a') as log:
        def note(state):
            print(json.dumps(dict(when=time.time(), state=state, free=free(), **r)), file=log, flush=True)
        note('verified')
        directory = os.open(p.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fd = os.open(p.name, os.O_RDWR | os.O_NOFOLLOW, dir_fd=directory)
            try:
                fcntl.fcntl(fd, fcntl.F_SETLEASE, fcntl.F_WRLCK)
                require(inspect(r) == group and still())
                entry = os.stat(p.name, dir_fd=directory, follow_symlinks=False)
                require(os.path.samestat(entry, start) and entry.st_ctime_ns == start.st_ctime_ns)
                require(os.path.samestat(entry, os.fstat(fd)) and entry.st_nlink == 1)
                require(fcntl.fcntl(fd, fcntl.F_GETLEASE) == fcntl.F_WRLCK)
                os.unlink(p.name, dir_fd=directory)
            finally:
                os.close(fd)
        finally:
            os.close(directory)
        note('released')
    return True


def service(rows, owner):
    threshold = LOW
    def still():
        return free() < threshold and armed(owner)
    if not still():
        return
    for r in sorted(rows, key=lambda x: (x['folder'], -x['blocks'])):
        if not still():
            return
        before = free()
        try:
            if release(r, still):
                if free() <= before:
                    return
                threshold = TARGET
        except (FileNotFoundError, ValueError):
            continue
        except OSError as exc:
            print(time.time(), r['name'], type(exc).__name__, flush=True)
            return


def watch(digest, owner):
    signal.signal(signal.SIGIO, signal.SIG_IGN)
    require(current(owner))
    with (A / 'coldguard182.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print('READY', os.getpid(), owner, len(load(digest)), flush=True)
        while (A / 'run182.pid').read_text().strip() == str(owner[0]):
            try:
                if not current(owner):
                    break
            except (FileNotFoundError, ProcessLookupError):
                break
            if free() < LOW:
                service(load(digest), owner)
            time.sleep(30)
        print('END', time.time(), flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'check':
        eligible = [inspect(r) for r in load(sys.argv[2])]
        print('eligible', len(eligible), 'in use', len(space.busy(eligible)))
    else:
        require(len(sys.argv) == 4)
        watch(sys.argv[1], (int(sys.argv[2]), sys.argv[3]))
