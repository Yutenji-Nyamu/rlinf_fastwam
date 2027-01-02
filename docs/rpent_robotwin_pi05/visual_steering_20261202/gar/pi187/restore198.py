"""Restore all or selected historic GAR paths from an authenticated, checksum-pinned manifest."""
import argparse
import collections
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import quote

DATA='yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221'
OLD='yutenjiNyamu/RoboTwin-pi05-Evaluations-261214'
BASE='evaluation/gar-history-198/'
SUMMARY=Path(__file__).with_name('storage198.json')


def safe(name):
    path=PurePosixPath(name)
    if not path.parts or path.is_absolute() or '..' in path.parts or '\\' in name or ':' in name:
        raise ValueError('invalid archive name')
    return path


def checked(repo,key,pair,cache):
    if repo not in (DATA,OLD):
        raise ValueError('unrecognized collection')
    safe(key)
    dest=cache/pair[0]
    if not dest.exists():
        import requests
        url='https://www.modelscope.cn/datasets/'+repo+'/resolve/master/'+quote(key)
        with requests.get(url,stream=True,timeout=(20,120))as r,tempfile.NamedTemporaryFile(dir=cache, delete=False)as out:
            r.raise_for_status()
            for b in r.iter_content(4<<20):
                out.write(b)
        Path(out.name).replace(dest)
    h=hashlib.sha256()
    with dest.open('rb')as f:
        for b in iter(lambda:f.read(4<<20),b''):
            h.update(b)
    if [h.hexdigest(),dest.stat().st_size]!=pair:
        raise ValueError(key)
    return dest


def plan(index,groups):
    jobs=collections.defaultdict(list)
    for tag in groups:
        for name,h in index['files'][tag].items():
            repo,key,member=index['objects'][h]
            jobs[repo,key].append((safe(tag)/safe(name),h,member))
    return jobs


def restore(z,entry,target):
    rel,h,member=entry
    if rel.suffix!='.npz':
        raise ValueError(rel)
    payload=z.read(member)
    if hashlib.sha256(payload).hexdigest()!=h:
        raise ValueError(member)
    f=target/rel
    f.parent.mkdir(exist_ok=True,parents=True)
    if f.resolve()!=f:
        raise ValueError(rel)
    with f.open('xb') as output:
        output.write(payload)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('target',type=Path)
    p.add_argument('--group',action='append',help='Repeat to choose specific groups. Default is all five.')
    args=p.parse_args()
    out=args.target.resolve()
    if out.exists():
        raise FileExistsError(out)
    spec=json.loads(SUMMARY.read_bytes())['snapshots']
    with tempfile.TemporaryDirectory()as tmp:
        cache=Path(tmp)
        archive=checked(DATA,BASE+'restore.zip',spec['files']['restore.zip'],cache)
        with zipfile.ZipFile(archive)as z:
            index=json.loads(z.read('restore.json'))
        jobs=plan(index,set(args.group or index['files']))
        out.mkdir(parents=True)
        for (repo,key),entries in jobs.items():
            info=index['new'][Path(key).name] if key.startswith(BASE) else index['sources'][repo][key]
            f=checked(repo,key,info,cache)
            with zipfile.ZipFile(f) as z:
                for entry in entries:
                    restore(z,entry,out)
            f.unlink()  # only the temporary downloaded archive
        print('Restored',sum(map(len,jobs.values())),'files from',len(jobs),'archives')


if __name__=='__main__':
    main()
