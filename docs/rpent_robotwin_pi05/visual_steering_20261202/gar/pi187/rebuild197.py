"""Verify all October policy files by reconstructing the exact saved ZIPs, including timestamps."""
import collections
import copy
import hashlib
import io
import json
import os
import struct
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from modelscope.hub.api import HubApi
from october197 import R, ROOT, REPO, URL, OUT, need, save, stamp


def central(key, size):
    def get(s, start):
        with s.get(URL+key, headers={'Range': f'bytes={start}-'}, timeout=(15, 60), stream=True) as r:
            need(r.status_code == 206 and r.headers['Content-Range'] == f'bytes {start}-{size-1}/{size}')
            block = r.content
            need(len(block) == size - start)
            return block
    with requests.Session() as s:
        s.trust_env = False
        tail = get(s, size - 22)
        magic, disk, first, n, count, length, offset, comment = struct.unpack('<4s4H2IH', tail)
        need(magic == b'PK\x05\x06' and offset + length == size - 22 and not comment and 0 < length < 16*2**20)
        with zipfile.ZipFile(io.BytesIO(get(s, offset))) as z:
            need(len(z.infolist()) == count)
            return z.infolist()


def reconstruct(item):
    key, rec = item
    path = OUT / (Path(key).stem + '.json')
    if path.is_file():
        old = json.loads(path.read_bytes())
        need(old['key'] == key and old['zip'] == rec['sha256'])
        return old
    entries = central(key, rec['bytes'])
    files, changed = {}, {}
    need(len(entries) == sum(rec['counts'].values()))
    with tempfile.TemporaryFile(dir=OUT) as fp:
        with zipfile.ZipFile(fp, mode='w') as dst:
            for e in entries:
                name = e.filename
                need(name not in files and not Path(name).is_absolute() and '..' not in Path(name).parts)
                f = ROOT / name
                ident = stamp(f)
                raw = f.read_bytes()
                need(stamp(f) == ident)
                data = raw  # All 120,628 source files were byte-identical. Fail if any differ.
                need(len(data) == e.file_size and zipfile.crc32(data) == e.CRC)
                dst.writestr(copy.copy(e), data, compresslevel=1)
                files[name] = [ident, hashlib.sha256(raw).hexdigest()]
        need(fp.tell() == rec['bytes'])
        h = hashlib.sha256()
        fp.seek(0)
        for b in iter(lambda: fp.read(4<<20), b''):
            h.update(b)
        need(h.hexdigest() == rec['sha256'])
    row = dict(key=key, zip=h.hexdigest(), files=files, changed=changed)
    save(path, row)
    print(time.time(), key, len(files), len(changed), flush=True)
    return row


def attempt(item):
    for i in range(3):
        try:
            return reconstruct(item)
        except requests.RequestException as exc:
            print('network', item[0], type(exc).__name__, flush=True)
            time.sleep(i+1)
    raise RuntimeError('incomplete')


def main():
    os.umask(0o077)
    OUT.mkdir(mode=0o700, exist_ok=True)
    need(OUT.resolve() == OUT and OUT.stat().st_uid == os.getuid())
    prior = json.loads((R.parent / 'extra148.json').read_bytes())
    need(prior['repo'] == REPO and prior['complete'])
    api = HubApi(endpoint='https://www.modelscope.cn')
    live = api.get_dataset_files(REPO, root_path='robotwin/policy', page_size=100)
    vol = {k:v for k,v in prior['files'].items() if k.startswith('robotwin/policy/')}
    need(len(live) == len(vol) == 26)
    for x in live:
        r = vol[x['Path']]
        need(r['sha256'] == x['Sha256'] and r['bytes'] == x['Size'])
    save(OUT/'live.json', {k:v['sha256'] for k,v in vol.items()})
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(attempt, sorted((k,v) for k,v in vol.items() if k.endswith('.zip'))))
    files, changed = {}, {}
    for row in rows:
        need(not files.keys() & row['files'].keys())
        files.update(row['files'])
        changed.update(row['changed'])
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
    save(OUT/'gap.json', dict(missing=missing, changed={k:files[k] for k in changed}))
    print('done', len(files), len(missing), len(changed), collections.Counter(Path(k).suffix for k in missing), flush=True)


if __name__ == '__main__':
    main()
