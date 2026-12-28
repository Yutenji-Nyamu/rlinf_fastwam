"""Portable, append-only 185 delta. Stage alongside archive185's existing scripts, on the data server."""
from pathlib import Path
from collections import Counter
import json, time, os, sys, re, hashlib, zipfile, fcntl
import numpy as np
HERE=Path(__file__).resolve().parent
H=HERE.parents[1]/'handoff182'
D=H/'recovery185'
J=H/'joint185'
OUT=Path('/data2')/Path.home().name/'gar185-recovery'
SOURCE='e51238de31d661a4b98b0301183e39eacf543d5c48ad38348d2c214a0d952079'
BASE='5ad5a81191b358c7b0e48ccf45b8a49b54fa01ba49b1e1f391bdb4cf46a821c5'
NEW='9e7a1de2c4ad3acc836471f34d97261e6de5d92dd520a5e6af98d9bd05dd1a45'
REPO='yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221'
PREFIX='gar/185-recovery/'
BASE_INDEX='evaluation/gar182-100k/hub182_pool.json'
NAMES=['rgb.zst','offsets.npy','views.npy','q.npy','execution.npz']
def digest(f):
    h=hashlib.sha256()
    with f.open('rb') as s:
        for b in iter(lambda:s.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def read(f):return json.loads(f.read_bytes())
def clean(b):
    assert os.fsencode(Path.home().name) not in b
    assert not re.search(rb'(?i)/(data2?|home)/|bearer |ssh-rsa|password|api_key|access_token|token=|127\.0\.0\.1|[a-z]:[/\\]users[/\\]',b)
    return b
def data(z):return clean((json.dumps(z,indent=1,ensure_ascii=False)+'\n').encode('utf-8'))
def commit(f,b):
    if f.exists():
        assert f.resolve()==f and f.read_bytes()==b
    else:
        tmp=f.with_suffix('.part')
        with tmp.open('xb') as t:t.write(b)
        tmp.replace(f)
def stamp(f):return dict(bytes=f.stat().st_size,sha256=digest(f))
def chunk(folder,rows):
    name=OUT/folder
    tmp=name.with_suffix('.part')
    checks={}
    with zipfile.ZipFile(tmp,'x',compression=zipfile.ZIP_STORED) as z:
        for row in rows:
            key=row['key'];root=D/'frames'/key
            assert re.fullmatch(r'repair185-[0124]-[0-9]+',key) and root.resolve()==root
            assert Path(row['folder'])==root and read(root/'pass.json')==row
            assert row['success'] and row['stable'] and row['source']=='replayed'
            assert row['style']=='recovery' and row['info_ok'] and row['drift']<1e-5
            n=row['n'];assert n==row['frames']==row['stop'] and row['starts']==list(range(row['cut'],n))
            assert 0<row['cut']<n
            off=np.load(root/'offsets.npy')
            assert len(off)==n+1 and np.all(off[1:]>off[:-1]) and off[0]==0
            assert off[-1]==(root/'rgb.zst').stat().st_size==row['bytes']
            assert np.load(root/'views.npy').nbytes==16*n
            with np.load(root/'execution.npz') as meta:
                assert set(meta.files)==set('act w q after robot intrinsic extrinsic'.split())
                assert all(meta[k].dtype.kind in 'fiu' for k in meta.files)
                assert meta['act'].shape==(n,14) and meta['q'].shape==(n+1,14)
                assert np.array_equal(meta['q'],np.load(root/'q.npy'))
                assert hashlib.sha256(meta['act'].tobytes()).hexdigest()==row['control']
                assert meta['extrinsic'].shape==(n,3,3,4)
            rec={}
            for k in NAMES:
                f=root/k
                assert f.is_file() and f.resolve()==f and f.stat().st_uid==os.getuid()
                h=hashlib.sha256()
                with z.open(key+'/'+k,'w') as target,f.open('rb')as src:
                    for b in iter(lambda:src.read(4<<20),b''):h.update(b);target.write(b)
                rec[k]=h.hexdigest()
            assert rec['rgb.zst']==row['sha256']
            r=dict(row,folder=key)
            z.writestr(key+'/pass.json',data(r))
            checks[key]=rec
    with zipfile.ZipFile(tmp) as z:
        assert len(z.namelist())==6*len(rows) and z.testzip() is None
    if name.exists():
        assert digest(tmp)==digest(name)
        tmp.unlink()
    else:tmp.replace(name)
    return checks
def main():
    assert __debug__ and not os.getenv('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    assert OUT.resolve()==OUT
    lock=(HERE/'delta185.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    src=D/'pi185-candidate.json';old=H/'joint/dense158/manifest159.json';new=J/'dense158/manifest159.json'
    assert digest(src)==SOURCE and digest(old)==BASE and digest(new)==NEW
    a=read(src);rows=a['items'];prev=read(old)
    assert len(prev)+108==2713 and rows+[]==read(new)[len(prev):] and read(new)[:len(prev)]==prev
    assert len(rows)==len({r['key']for r in rows})==86 and Counter(r['t']for r in rows)=={0:4,1:35,2:27,4:20}
    assert sum(r['n'] for r in rows)==22037 and sum(len(r['starts'])for r in rows)==18001
    audit=read(J/'audit185.json')
    schedule=J/'draws64.npy'
    assert audit['draw_sha256']==hashlib.sha256(np.load(schedule,mmap_mode='r').tobytes()).hexdigest() or audit['draw_sha256']==digest(schedule)
    files={};items=[];checks={}
    for i in range(0,len(rows),12):
        subset=rows[i:i+12];name=f'recovery-{i//12:02}.zip'
        # Size limit is on a complete trajectory, never on a time window.
        assert sum(r['bytes']for r in subset)<1020*1024**2
        checks.update(chunk(name,subset))
        items.extend(dict(r,folder=r['key'])for r in subset)
        files[name]=dict(**stamp(OUT/name),keys=[r['key']for r in subset])
        print(name,len(items),files[name]['bytes'],flush=True)
    for name,b in [('draws64.npy',schedule.read_bytes()),('draws64.json',data(read(J/'draws64.json'))),('README.md',clean((HERE/'delta185.md').read_bytes()))]:
        commit(OUT/name,b)
        files[name]=stamp(OUT/name)
    index=dict(version=185,base=BASE_INDEX,base_episodes=2713,base_physical=599683,episodes=2799,
        physical=617684,delta=86,starts=18001,frames=22037,by_task=a['by_task'],files=files,
        file_sha256=checks,items=items)
    commit(OUT/'delta185.json',data(index))
    files['delta185.json']=stamp(OUT/'delta185.json')
    commit(HERE/'delta185-sealed.json',data(dict(repo=REPO,prefix=PREFIX,files=files)))
    print('sealed',len(files),flush=True)
if __name__=='__main__':main()
