"""Pack by episode, never by sampled training windows. No video re-encoding."""
from pathlib import Path
import os,sys,json,re,hashlib,zipfile,time,shutil,collections
import numpy as np
from switch155 import M,G,read,write
from plan158 import D,digest
ROOT=Path('/data2/chenyiteng')
TARGET=ROOT/'gar-episodes159'
FILES=('rgb.npy','q.npy','execution.npz','pass.json')
def groups():
    rows=read(D/'manifest159.json')
    assert len(rows)==len({x['key']for x in rows})==390 and sum(x['n']for x in rows)==105852
    assert sum(len(x['starts'])for x in rows)+20080==116079
    text=json.dumps(rows)
    assert not re.search(r'(?i)(/(?:home|data2?|root)/|password|bearer |access_token|://)',text)
    out={}
    for tag in ('fast','careful','lift_high','follow','recovery'):
        i=0;batch=[];n=0
        for r in [r for r in rows if r['style']==tag]:
            assert re.fullmatch(r'[A-Za-z0-9_-]+',r['key'])
            first=r.get('cut',0)+int(bool(r.get('legacy')))
            assert r['starts']==list(range(first,r['stop'])) and 0<=first<r['stop']<=r['n']
            if n+r['n']>2150:
                out[f'GAR159-{tag}-{i:02d}.zip']=batch
                i+=1;batch=[];n=0
            batch.append(r);n+=r['n']
        if batch:out[f'GAR159-{tag}-{i:02d}.zip']=batch
    assert sum(map(len,out.values()))==390
    return out
def inspect(r):
    d=D/r['key']
    receipt=read(d/'pass.json')
    n=r['n']
    assert receipt['success'] and receipt['settled'] and receipt['n']==n
    assert d.resolve()==d and set(receipt['sha'])==set(FILES[:3])
    for k in FILES:
        f=d/k
        assert not f.is_symlink() and f.is_file()
        if k!='pass.json':assert digest(f)==receipt['sha'][k]
    rgb=np.load(d/'rgb.npy',mmap_mode='r')
    q=np.load(d/'q.npy',mmap_mode='r')
    assert rgb.shape==(n,3,240,320,3) and rgb.dtype==np.uint8
    assert q.shape==(n+1,14) and np.isfinite(q).all()
    with np.load(d/'execution.npz',allow_pickle=False)as data:
        assert sorted(data.files)==['commands','physical']
        assert data['commands'].shape==(n,14)and data['physical'].shape==(n,12)
        assert hashlib.sha256(data['commands'].tobytes()).hexdigest()==r['control']==receipt['control']
    return d
def package():
    plan=groups()
    assert read(D/'capture.json')['paired']==93 and read(M/'receipts159.json')['count']==20
    assert ROOT.is_dir()and ROOT.resolve()==ROOT and ROOT.stat().st_uid==os.getuid()
    TARGET.mkdir(exist_ok=True,mode=0o700)
    assert TARGET.resolve()==TARGET and TARGET.stat().st_uid==os.getuid()
    summary=dict(format='GAR159-episode-1',episodes=390,steps=105852,base_starts=20080,starts=116079,
                 cameras=['head','left_wrist','right_wrist'],volumes={},index=digest(D/'manifest159.json'))
    for name,rows in plan.items():
        dst=TARGET/name
        assert not dst.is_symlink()
        partial=dst.with_suffix('.part')
        assert not partial.is_symlink()
        if not dst.exists():
            with zipfile.ZipFile(partial,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
                for r in rows:
                    folder=inspect(r)
                    key='episodes/'+r['key']+'/'
                    for f in FILES:z.write(folder/f,key+f)
                    info={k:v for k,v in r.items() if k not in ('starts','guide','path','sha','sha256')}
                    z.writestr(key+'episode.json',json.dumps(info,sort_keys=True))
            with zipfile.ZipFile(partial)as test:assert test.testzip()is None
            partial.replace(dst)
        with zipfile.ZipFile(dst)as z:
            assert len(z.namelist())==5*len(rows)
            for r in rows:assert json.loads(z.read('episodes/'+r['key']+'/episode.json'))['control']==r['control']
        summary['volumes'][name]=dict(bytes=dst.stat().st_size,sha256=digest(dst),episodes=[r['key'] for r in rows])
        write(TARGET/'progress.json',summary)
        print(time.ctime(),name,len(rows),dst.stat().st_size,flush=True)
    write(M/'volume159.json',summary)
    return summary
if __name__=='__main__':
    if sys.argv[1]=='check':
        a=groups();print('volume plan',len(a),sum(map(len,a.values())),max(sum(r['n']for r in v)for v in a.values()))
    else:package()
