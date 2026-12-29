"""CPU only. Prepare the exact X186 addition under a fresh namespace. Never write the training deck."""
from pathlib import Path
import hashlib, json, zipfile, re, os, sys, fcntl, io, shutil, time, csv
import numpy as np
HERE=Path(__file__).resolve().parent
H=HERE.parents[1]/'handoff182'
D=H/'recoverwide'
P=H/'poolplus186/full'
E=P/'x186'
OUT=Path('/data2')/Path.home().name/'gar186-recovery'
REPO='yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221'
PREFIX='gar/186-recovery/'
BASE='evaluation/gar182-100k/hub182_pool.json'
PREV='gar/185-recovery/delta185.json'
ALT='xrecover186-0-53-smooth'
OLD='xrecover186-0-53'
SHA={
 'effective.json':'28a85ceb6bd6c3df160e2a9f1c7a23f282131eb02693723f751ef4e7ab3a78f0',
 'admitted.json':'388e4d74f527fba89072852790d5c271286319a3df0849e1f22ce209f1dd7d1b',
 'holdout.json':'0c4ccca44675efc797e35c3f4d610653402379597f25e020601982c275252b8c',
 'x186/prepared.json':'6021c9a190401940c8b6ec55057d90675b4d1e608f92561b65f44f0335a777ec',
 'x186/draws.npy':'7b385286ad3959f0a2ad2758b4adff78c7a03cb4f30ffa4646c27e0522d3fedf'}
VOLUMES=[f'xrecovery-{i:02d}.zip' for i in range(11)]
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
    assert re.fullmatch(r'xrecover186-[0-4]-[0-9]+',k) or k==ALT
    assert k!=OLD
    return (D/'alternative' if k==ALT else D)/'frames'/k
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
    if m:
        with np.load(f/'plans.npz')as plans:
            assert set(plans.files)=={f'{side}{i}_{name}' for side in 'lr' for i in range(1,a+1)
                for name in ('status','request','position','velocity')}
            for name in plans.files:
                u=plans[name]
                if name.endswith('status'):assert u.item()=='Success'
                else:assert u.dtype.kind in 'fiu'and np.isfinite(u).all()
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
    lock=(HERE/'msplus186-pack.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for k,h in SHA.items():assert digest(P/k)==h
    meta=read(E/'prepared.json')
    assert meta['new_action_source']=='issued' and meta['added_draws']==184053 and meta['independent']==73
    assert digest(H/'joint185/dense158/manifest159.json')=='9e7a1de2c4ad3acc836471f34d97261e6de5d92dd520a5e6af98d9bd05dd1a45'
    assert digest(P/'joint185/dense158/manifest159.json')==meta['manifest']
    rows=read(P/'effective.json')['items']
    assert read(H/'joint185/dense158/manifest159.json')+rows==read(P/'joint185/dense158/manifest159.json')
    assert len({r['key']for r in rows})==len(rows)==124 and sum(r['n']for r in rows)==29783
    selected,=[r for r in rows if r['t']==0 and r['seed']==53]
    assert selected['key']==ALT and selected['cut']==30 and selected['n']==264
    audit=read(D/'verified_issued.json')['items']+read(D/'alternative/verified_issued.json')['items']
    audit={v['key']:v for v in audit}
    added=read(P/'admitted.json')
    assert len(added)==len(rows)
    rows=[valid(r)for r in rows]
    print(time.strftime('%T'),'all 124 sources and plans checked',flush=True)
    files={};checks={}
    def add(k,b):
        put(OUT/k,b)
        files[k]=stamp(OUT/k)
    add('draws256.npy',(E/'draws.npy').read_bytes())
    cfg={k:meta[k] for k in ('variant','episodes','starts','windows','batch','steps','mask_seed','by_task','by_category',
         'added_by_task','added_draws','added_episodes','added_starts','independent','new_action_source','draws','source_draws')}
    cfg.update(window=160,physical_base=617684,expanded_base=824493,expanded=846895,
               new_observation='q[t]',new_action='act[t]',action_layout='two arms: xyz, rotation (6), closure')
    add('draws256.json',data(cfg))
    for name in ('admitted.json','holdout.json'):add(name,clean((P/name).read_bytes()))
    def last(key,out):
        x=np.load(E/(key+'.npy'),mmap_mode='r')[-22402:]
        assert x.dtype.kind in 'fiu' and np.isfinite(x).all()
        b=io.BytesIO();np.save(b,x,allow_pickle=False)
        add(out+'.npy',b.getvalue());return x
    a=last('actions','issued20');s=last('proprio','state20');l=last('lookup','lookup-extra')
    assert a.shape==s.shape==(22402,20) and l.shape==(22402,4)
    draws=np.load(OUT/'draws256.npy')
    assert draws.shape==(7680000,)and draws.dtype.kind in 'iu'and 0<=draws.min()and draws.max()<846895
    counts=np.bincount(draws,minlength=846895);assert counts[824493:].sum()==184053
    by_task=[];n=0
    for i,(r,b) in enumerate(zip(rows,added)):
        item=audit[r['key']];end=n+len(r['starts'])
        assert item['target']=='issued'and item['control']==r['control']and item['sha256']==r['sha256']
        assert b['key']==r['key']and b['start']==824493+n and b['physical']==617684+n
        assert b['draws']==counts[824493+n:824493+end].sum()
        assert hashlib.sha256(a[n:end].tobytes()).hexdigest()==item['action_hash']
        assert hashlib.sha256(s[n:end].tobytes()).hexdigest()==item['state_hash']
        assert (l[n:end,0]==2799+i).all()and np.array_equal(l[n:end,1],r['starts'])
        assert np.array_equal(l[n:end,3],np.arange(617684+n,617684+end))
        n=end
    assert n==22402
    for i in range(5):
        group=[r for r in rows if r['t']==i]
        by_task.append(dict(task=group[0]['task'],episodes=len(group),starts=sum(len(r['starts']) for r in group)))
    for i,k in enumerate(VOLUMES):
        group=rows[12*i:12*i+12]
        checks.update(chunk(k,group))
        files[k]=dict(**stamp(OUT/k),keys=[r['key'] for r in group])
    assert sum('plans.npz'in d for d in checks.values())==16
    idx=dict(version='X186',base=BASE,parent=PREV,parent_sha256='a1e7eff7300eda719a4af5f8e26d799e02c3effc77b1026ed746e388ffc4f737',
          base_episodes=2799,base_physical=617684,episodes=2923,physical=640086,delta=124,starts=22402,frames=29783,
          by_task=by_task,files=files.copy(),file_sha256=checks,items=rows)
    add('delta186.json',data(idx))
    add('README.md',clean((HERE/'msplus186_readme.md').read_bytes()))
    put(HERE/'msplus186_sealed.json',data(dict(repo=REPO,prefix=PREFIX,files=files)))
    print('sealed',len(files),sum(r['bytes']for r in files.values()),digest(HERE/'msplus186_sealed.json'),flush=True)
if __name__=='__main__':main()
