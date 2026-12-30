"""CPU only. Prepare the exact X187 addition under a fresh namespace. Never write the training deck."""
from pathlib import Path
import hashlib, json, zipfile, re, os, sys, fcntl, io, shutil, time, csv
import numpy as np
HERE=Path(__file__).resolve().parent
H=HERE.parents[1]/'handoff182'
D=H/'recover187'
P=H/'pool187/full'
E=P/'x186'
OUT=Path('/data2')/Path.home().name/'gar187-recovery'
REPO='yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221'
PREFIX='gar/187-recovery/'
BASE='evaluation/gar182-100k/hub182_pool.json'
PREV='gar/186-recovery/delta186.json'
SHA={'effective.json':'d555465f055f61e71a5b9df55e67a39a9bb1a5a33d9e551afaec6dbdc82b9233',
     'x186/draws50.npy':'febba963f9b5517d69290741c0084a3e0adea2dc3689f7d99b18e336d6e69259'}
VOLUMES=[f'xrecovery-{i:02d}.zip' for i in range(5)]
AUX=['draws256.npy','draws256.json','issued20.npy','state20.npy','lookup-extra.npy','admitted.json','holdout.json']
NAMES=['rgb.zst','offsets.npy','views.npy','q.npy','execution.npz']
read=lambda p:json.loads(p.read_bytes())
def sha(source):
    h=hashlib.sha256()
    for block in iter(lambda:source.read(4<<20),b''): h.update(block)
    return h.hexdigest()
def digest(path):
    with path.open('rb')as f:return sha(f)
def stamp(path):return dict(bytes=path.stat().st_size,sha256=digest(path))
def clean(b):
    assert os.fsencode(Path.home().name)not in b
    assert not re.search(rb'(?i)/(data2?|home)/|bearer |ssh-rsa|password|api_key|access_token|token=|127\.0\.0\.1|[a-z]:[/\\]users[/\\]',b)
    return b
def data(d):return clean((json.dumps(d,ensure_ascii=False,indent=1,allow_nan=False)+'\n').encode())
def put(path,b):
    if path.exists():
        assert path.resolve()==path and path.read_bytes()==b
        return
    tmp=path.with_suffix(path.suffix+'.partial')
    with tmp.open('xb')as f:f.write(b)
    tmp.replace(path)
def folder(k):
    assert re.fullmatch(r'react187-[0-4]-[0-9]+',k)
    return D/'frames'/k
def valid(r):
    k=r['key'];f=folder(k);n=r['n'];a=r['cut']
    assert f==Path(r['folder'])==f.resolve()and read(f/'pass.json')==r
    assert r['spp']==32 and r['drift']==0 and r['success'] and r['stable'] and r['info_ok'] and r['valid']
    assert n==r['frames']==r['stop']and 0<a<n and r['starts']==list(range(a,n))
    assert r['style']=='recovery'and r['source']=='replayed'
    off=np.load(f/'offsets.npy')
    assert off.shape==(n+1,)and off[0]==0 and off[-1]==r['bytes'] and (np.diff(off)>0).all()
    assert np.load(f/'views.npy').nbytes==16*n
    with np.load(f/'execution.npz') as z:
        assert set(z.files)==set('q robot w after act ee suffix intrinsic extrinsic'.split())
        assert all(z[q].dtype.kind in 'fiu' and np.isfinite(z[q]).all() for q in z)
        assert z['q'].shape==(n+1,14)and z['act'].shape==(n,14)
        assert z['intrinsic'].shape==(3,3,3)and z['extrinsic'].shape==(n,3,3,4)
        assert np.array_equal(z['q'],np.load(f/'q.npy'))
        assert hashlib.sha256(z['act'].tobytes()).hexdigest()==r['control']
        assert hashlib.sha256(z['act'][a:].tobytes()).hexdigest()==r['suffix']
        m=len(z['ee'])
        assert m==(a if r['control_space']=='ee_then_qpos'else 0)
        assert np.array_equal(z['suffix'][a-m:],z['act'][a:])
    assert not m and r['control_space']=='qpos'
    return dict(r,folder=k)
def chunk(name,rows):
    dst=OUT/name;tmp=dst.with_suffix('.part')
    checks={}
    if not dst.exists():
        with zipfile.ZipFile(tmp,'x',compression=zipfile.ZIP_STORED) as z:
            for row in rows:
                k=row['key'];d=folder(k)
                for fn in NAMES+(['plans.npz'] if row['control_space']=='ee_then_qpos' else []):
                    path=d/fn
                    assert path==path.resolve()and path.is_file()and path.stat().st_uid==os.getuid()
                    z.write(path,k+'/'+fn)
                z.writestr(k+'/pass.json',data(row))
        assert tmp.stat().st_size<1024**3
    with zipfile.ZipFile(dst if dst.exists()else tmp) as z:
        for r in rows:
            k=r['key'];rec={}
            assert z.read(k+'/pass.json')==data(r)
            for fn in NAMES+(['plans.npz'] if r['control_space']=='ee_then_qpos'else []):
                with z.open(k+'/'+fn)as fp:rec[fn]=sha(fp)
                assert rec[fn]==(r['sha256'] if fn=='rgb.zst'else digest(folder(k)/fn))
            checks[k]=rec
        assert len(z.namelist())==sum(1+len(x)for x in checks.values())
    if not dst.exists():tmp.replace(dst)
    print(time.strftime('%T'),name,round(dst.stat().st_size/2**20,1),'MiB',flush=True)
    return checks
def main():
    assert __debug__ and not os.getenv('CUDA_VISIBLE_DEVICES')
    os.nice(7)
    OUT.mkdir(exist_ok=True)
    assert OUT.resolve()==OUT and OUT.stat().st_uid==os.getuid()and shutil.disk_usage(OUT).free>12*2**30
    lock=(HERE/'msplus187-pack.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for k,h in SHA.items():assert digest(P/k)==h
    meta=read(E/'prepared50.json')
    assert not meta['rehearsal'] and meta['steps']==50000 and meta['independent']==64
    rows=read(P/'effective.json')['items']
    parent=H/'poolplus186/full/joint185/dense158/manifest159.json'
    assert digest(parent)=='d62c9f9a637b259f0856fc6287074afbbdbef038d677d2b2964e47f6c77d6d2b'
    assert read(parent)+rows==read(P/'joint185/dense158/manifest159.json')
    assert len({r['key']for r in rows})==len(rows)==58 and sum(r['n']for r in rows)==13928
    audit=read(D/'verified_issued.json')['items']
    audit={v['key']:v for v in audit}
    added=read(P/'admitted.json')
    assert len(added)==len(rows)
    rows=[valid(r)for r in rows]
    print(time.strftime('%T'),'all 58 sources and controls checked',flush=True)
    files={};checks={}
    def add(k,b):
        put(OUT/k,b)
        files[k]=stamp(OUT/k)
    add('draws256.npy',(E/'draws50.npy').read_bytes())
    cfg=dict(meta,window=160,physical_base=640086,expanded_base=846895,expanded=857843,
             new_observation='q[t]',new_action='act[t]',action_layout='two arms: xyz, rotation (6), closure',
             status='sampling plan only. admitted.json counts the first 30000 updates',
             parent='gar/186-recovery/delta186.json')
    add('draws256.json',data(cfg))
    for name in ('admitted.json','holdout.json'):add(name,clean((P/name).read_bytes()))
    def last(key,out):
        x=np.load(E/(key+'.npy'),mmap_mode='r')[-10948:]
        assert x.dtype.kind in 'fiu' and np.isfinite(x).all()
        b=io.BytesIO();np.save(b,x,allow_pickle=False)
        add(out+'.npy',b.getvalue());return x
    a=last('actions','issued20');s=last('proprio','state20');l=last('lookup','lookup-extra')
    assert a.shape==s.shape==(10948,20) and l.shape==(10948,4)
    draws=np.load(OUT/'draws256.npy')
    assert draws.shape==(12800000,)and draws.dtype.kind in 'iu'and 0<=draws.min()and draws.max()<857843
    early=np.bincount(draws[:7680000],minlength=857843)
    counts=np.bincount(draws,minlength=857843);assert counts[846895:].sum()==118190
    by_task=[];n=0
    for i,(r,b) in enumerate(zip(rows,added)):
        item=audit[r['key']];end=n+len(r['starts'])
        assert item['target']=='issued'and item['control']==r['control']and item['sha256']==r['sha256']
        assert b['key']==r['key']and b['start']==846895+n and b['physical']==640086+n
        assert b['draws']==early[846895+n:846895+end].sum()
        assert hashlib.sha256(a[n:end].tobytes()).hexdigest()==item['action_hash']
        assert hashlib.sha256(s[n:end].tobytes()).hexdigest()==item['state_hash']
        assert (l[n:end,0]==2923+i).all()and np.array_equal(l[n:end,1],r['starts'])
        assert np.array_equal(l[n:end,3],np.arange(640086+n,640086+end))
        n=end
    assert n==10948
    tasks=read(H/'poolplus186/full/effective.json')['items']
    for i in range(5):
        group=[r for r in rows if r['t']==i]
        by_task.append(dict(task=next(r['task']for r in tasks if r['t']==i),episodes=len(group),starts=sum(len(r['starts']) for r in group)))
    for i,k in enumerate(VOLUMES):
        group=rows[12*i:12*i+12]
        checks.update(chunk(k,group))
        files[k]=dict(**stamp(OUT/k),keys=[r['key'] for r in group])
    assert len(checks)==58
    idx=dict(version='X187',base=BASE,parent=PREV,parent_sha256='a3acb6469ad6b95956d8f061f7db071400d551e4355893dd93341629d97d385e',
          base_episodes=2923,base_physical=640086,episodes=2981,physical=651034,delta=58,starts=10948,frames=13928,
          by_task=by_task,files=files.copy(),file_sha256=checks,items=rows)
    add('delta187.json',data(idx))
    # Relative links in the dataset card, absolute links in the Git copy.
    prefix=b'https://www.modelscope.cn/datasets/'+REPO.encode()+b'/resolve/master/'
    card=(HERE/'msplus187_readme.md').read_bytes()
    card=card.replace(prefix+b'evaluation/',b'../../evaluation/').replace(prefix+b'gar/',b'../')
    add('README.md',clean(card))
    put(HERE/'msplus187_sealed.json',data(dict(repo=REPO,prefix=PREFIX,files=files)))
    print('sealed',len(files),sum(r['bytes']for r in files.values()),digest(HERE/'msplus187_sealed.json'),flush=True)
if __name__=='__main__':main()
