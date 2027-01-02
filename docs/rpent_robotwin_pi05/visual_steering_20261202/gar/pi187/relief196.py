"""Three additional pi187 scratch items. Marking and checking never reclaim space."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import guard187

R = Path(__file__).resolve().parent
H = R.parent.parent / 'handoff182'
A = H / 'pi187'
HOME = Path.home()
CACHE = HOME / '.cache/uv'
TOOLS = {
    '6': HOME / 'miniforge3/bin/uv',
    '7': Path('/data') / HOME.name / 'projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/uv',
}
RESTORE = HOME / 'gar183/restore187-test'
BUILD = R.parent / 'ms187'
LIST = A / 'storage-review-196.json'
old = guard187.old
stamp = old.s.identity
GiB = 2**30


def require(ok):
    if not ok:
        raise ValueError('scope or file changed')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as fp:
        for block in iter(lambda: fp.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def exact(path):
    require(path.resolve(strict=True) == path and path.is_file())
    return stamp(path)


def originals(name):
    return (H / ('recover187' if name.startswith('frames/') else 'pool187/full')) / name


def packages():
    """Use whole packages. Do not unlink any cache contents by hand."""
    require(CACHE.resolve() == CACHE and CACHE.stat().st_uid == os.getuid())
    archive = CACHE / 'archive-v0'
    groups, skip, seen = {}, set(), set()
    for bucket, version in [('wheels-v6','6'), ('wheels-v7','7'), ('sdists-v9','6'), ('sdists-v10','7')]:
        for link in sorted((CACHE / bucket).rglob('*')):
            if not link.is_symlink():
                continue
            src = link.resolve()
            if src.parent != archive:
                continue
            require(src not in seen)
            seen.add(src)
            meta = list(src.glob('*.dist-info/METADATA'))
            wheel = bucket.startswith('wheels')
            name = link.parent.name if wheel else link.name.split('-')[0].lower().replace('_','-')
            key = version + '/' + name
            if (not re.fullmatch('[a-z0-9][a-z0-9.-]*', name) or len(meta) != 1 or
                    meta[0].parent.name.split('-')[0].lower().replace('_','-') != name or
                    link.relative_to(CACHE).parts[1] not in ('pypi','index')):
                skip.add(key)
                continue
            try:
                fingerprint = hashlib.sha256()
                size = 0
                for f in sorted(src.rglob('*')):
                    identity = stamp(f)
                    fingerprint.update(str((f.relative_to(src), identity)).encode())
                    if f.is_file():
                        size += identity[4] * 512
                groups.setdefault(key, []).append([str(link.relative_to(CACHE)), src.name,
                                                   fingerprint.hexdigest(), size])
            except (OSError, ValueError):
                skip.add(key)
    return {k:v for k,v in groups.items() if k not in skip}


def inventory():
    copies, staged = {}, {}
    for f in sorted(RESTORE.rglob('*')):
        if not f.is_file():
            continue
        name = str(f.relative_to(RESTORE))
        main = originals(name)
        if main.is_file() and main.stat().st_size == f.stat().st_size:
            sha = digest(f)
            if digest(main) == sha and not main.samefile(f):
                copies[name] = [exact(f), sha]
    verified = json.loads((BUILD / 'repro186_checked.json').read_bytes())
    require(verified['prefix'] == 'evaluation/xgar186-50k/')
    for name, rec in verified['files'].items():
        require(name == Path(name).name)
        f = BUILD / 'repro186' / name
        require(exact(f)[2] == rec['bytes'] and digest(f) == rec['sha256'])
        staged['repro186/' + name] = [exact(f), rec['sha256']]
    for name in ['follow', 'runtime', 'autonomous-0']:
        f = BUILD / 'repro186' / (name + '.part')
        sha = digest(f)
        require(sha == staged['repro186/' + name + '.zip'][1])
        staged['repro186/' + f.name] = [exact(f), sha]
    f = BUILD / 'early-partial-panel.zip'
    staged[f.name] = [exact(f), digest(f)]
    require(len(copies) == 297 and len(staged) == 19)
    return dict(restore=copies, build=staged, uv=packages(),
                cli={k:digest(v) for k,v in TOOLS.items()}, receipt=digest(BUILD / 'repro186_checked.json'),
                excludes=['october-replay', '186-audit'], supersedes='190: restore187, uv-exclusive, 186-build-temp only')


def report(rows):
    uv = rows['uv']
    used = {k:sum(v[0][4]*512 for v in rows[k].values()) for k in ('restore','build')}
    used['uv'] = sum(x[-1] for v in uv.values() for x in v)
    return dict(gib={k:round(v/GiB,5) for k,v in used.items()}, counts={k:len(rows[k]) for k in used})


def free_one(root, group, rows, needed):
    if root == BUILD:
        require(digest(BUILD / 'repro186_checked.json') == rows['receipt'])
    eligible = {}
    for name, (identity, sha) in rows[group].items():
        f = root / name
        if f.is_file() and exact(f) == identity:
            eligible[name] = identity
    if not eligible or old.s.busy([dict(root=str(root), files=eligible)]):
        return
    for name, identity in sorted(eligible.items(), key=lambda kv:-kv[1][4]):
        f, sha = root / name, rows[group][name][1]
        if root == RESTORE and (not originals(name).is_file() or digest(originals(name)) != sha):
            continue
        if digest(f) != sha or exact(f) != identity or not needed():
            continue
        print(time.time(), 'release', group, name, flush=True)
        f.unlink()


def clean_uv(rows, needed):
    if not needed():
        return
    for p in Path('/proc').glob('[0-9]*/comm'):
        try:
            if p.stat().st_uid == os.getuid() and p.read_text().strip() in ('uv','uvx'):
                return
        except FileNotFoundError:
            pass
    live = packages()
    if old.s.busy([dict(root=str(CACHE), files={})]):
        return
    for key, files in sorted(rows['uv'].items(), key=lambda kv:-sum(x[-1] for x in kv[1])):
        if live.get(key) != files:
            continue
        version, name = key.split('/')
        cli = TOOLS[version]
        if digest(cli) != rows['cli'][version] or not needed():
            return
        print(time.time(), 'uv', version, name, flush=True)
        subprocess.run([str(cli),'cache','clean',name,'--cache-dir',str(CACHE),'--offline','--no-config'],
                       stdin=subprocess.DEVNULL, check=True, timeout=45)


def serve(rows, owner, key):
    def needed():
        return (not (R / 'hold.relief196').exists() and not (old.A / 'hold.space185').exists()
                and old.need(owner) == key)
    with (old.A / 'scratch182.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not needed():
            return
        if key[1] == 'data':
            free_one(BUILD, 'build', rows, needed)
        elif key[1] == 'home':
            free_one(RESTORE, 'restore', rows, needed)
            clean_uv(rows, needed)


def main():
    os.umask(0o077)
    guard187.enable()
    if sys.argv[1:] == ['mark']:
        rows = inventory()
        with LIST.open('x') as fp:
            json.dump(rows, fp, sort_keys=True)
        print(digest(LIST), report(rows))
        return
    mode, seal = sys.argv[1:]
    require(mode in ('check', 'watch') and digest(LIST) == seal)
    rows = json.loads(LIST.read_bytes())
    if mode == 'check':
        print(dict(scope=report(rows), matches=rows == inventory(), pending=old.need(old.leader())))
        return
    with (R / 'relief196.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(time.time(), os.getpid(), seal, report(rows), flush=True)
        while not (R / 'hold.relief196').exists() and not (old.A / 'hold.space185').exists():
            time.sleep(30)
            try:
                if old.s.read(old.A / 'foreground.json')['name'] == 'research_done':
                    return
                owner = old.leader()
                key = old.need(owner)
                if key and digest(LIST) == seal:
                    serve(rows, owner, key)
            except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                print(time.time(), type(exc).__name__, flush=True)


if __name__ == '__main__':
    main()
