"""Compare the original policy evaluation tree to the 25 public, immutable-by-digest archives."""
from concurrent.futures import ThreadPoolExecutor
import collections
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import time
import zipfile
import requests

R = Path(__file__).resolve().parent
OUT = R / 'october197'
ROOT = Path('/data') / Path.home().name / 'results/pi05-policy-eval'
REPO = 'yutenjiNyamu/RT2-Dojo-Evaluation-Backup-261222'
URL = 'https://www.modelscope.cn/datasets/' + REPO + '/resolve/master/'


def need(ok):
    if not ok:
        raise ValueError('archive scope or content mismatch')


def stamp(f):
    st = f.lstat()
    need(st.st_uid == os.getuid() and stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and f.resolve() == f)
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_blocks]


def save(path, data):
    with tempfile.NamedTemporaryFile(dir=OUT, delete=False) as t:
        t.write(json.dumps(data, sort_keys=True).encode())
    os.replace(t.name, path)


def examine(item):
    key, rec = item
    path = OUT / (Path(key).stem + '.json')
    if path.exists():
        saved = json.loads(path.read_bytes())
        need(saved['zip'] == rec['sha256'] and saved['key'] == key)
        return saved
    with requests.Session() as s, tempfile.TemporaryFile(dir=OUT) as fp:
        s.trust_env = False
        h = hashlib.sha256()
        with s.get(URL + key, stream=True, timeout=(15, 100)) as reply:
            need(reply.status_code == 200)
            for b in reply.iter_content(2**20):
                h.update(b)
                fp.write(b)
        need(fp.tell() == rec['bytes'] and h.hexdigest() == rec['sha256'])
        files, changed = {}, {}
        with zipfile.ZipFile(fp) as z:
            for x in z.infolist():
                name = x.filename
                need('..' not in Path(name).parts and not name.startswith('/') and name not in files)
                f = ROOT / name
                ident = stamp(f)
                sha = hashlib.sha256(f.read_bytes()).hexdigest()
                archived = hashlib.sha256(z.read(x)).hexdigest()
                need(stamp(f) == ident)
                if sha != archived:
                    changed[name] = archived
                files[name] = [ident, sha]
        need(len(files) == sum(rec['counts'].values()))
        row = dict(key=key, zip=h.hexdigest(), files=files, changed=changed)
        save(path, row)
        print(time.time(), key, len(files), len(changed), flush=True)
        return row


def attempt(item):
    for i in range(4):
        try:
            return examine(item)
        except Exception as exc:
            print('retry', item[0], type(exc).__name__, i, flush=True)
            if i == 3:
                return
            time.sleep(4 * (i+1))


def main():
    os.umask(0o077)
    OUT.mkdir(mode=0o700, exist_ok=True)
    need(OUT.resolve() == OUT and OUT.stat().st_uid == os.getuid())
    prior = json.loads((R.parent / 'extra148.json').read_bytes())
    need(prior['repo'] == REPO and prior['complete'])
    vol = {k:v for k,v in prior['files'].items() if k.startswith('robotwin/policy/') and k.endswith('.zip')}
    need(set(vol) == {f'robotwin/policy/policy-{i:03}.zip' for i in range(1,26)})
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(attempt, sorted(vol.items())))
    need(all(rows))
    files, changed = {}, {}
    for r in rows:
        need(not files.keys() & r['files'].keys())
        files.update(r['files'])
        changed.update(r['changed'])
    missing = {}
    for f in ROOT.rglob('*'):
        need(not f.is_symlink())
        if f.is_file():
            name = str(f.relative_to(ROOT))
            ident = stamp(f)
            if name in files:
                need(ident == files[name][0])
            else:
                missing[name] = [ident, hashlib.sha256(f.read_bytes()).hexdigest()]
    save(OUT / 'gap.json', dict(missing=missing, changed={k:files[k] for k in changed}))
    print('done', len(files), len(missing), len(changed), collections.Counter(Path(k).suffix for k in missing), flush=True)


if __name__ == '__main__':
    main()
