"""Make the two-control comparisons from the actual three-view teacher captures."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,os,sys,time,zipfile,hashlib
import numpy as np
from frames182 import Pixels
from ordertext182 import paired
A=Path(__file__).resolve().parent
OUT=A/'comparisons'
PAIRS={1:['1-00-receive--1.00','1-00-receive-+1.00'],
       2:['2-00-altitude--0.70','2-00-altitude-+1.25'],
       3:['3-39-original_order','3-39-reverse-+1.88'],
       4:['4-17-tea_first-+1.00','4-17-scanner_first-+1.00']}
def read(f):return json.loads(f.read_bytes())
def checksum(file):
    h=hashlib.sha256()
    with file.open('rb')as f:
        for piece in iter(lambda:f.read(4*2**20),b''):h.update(piece)
    return h.hexdigest()
def pack(job):
    t,i,key=job
    p=A/'frames'/key;f=OUT/f'{t}-{i}.npz'
    if not(p/'pass.json').exists():return
    r=paired(read(p/'pass.json'))
    assert r['style']=='follow' and r['key']==key and r['stable'] and r['success'] and r['frames']==r['n']
    if not f.is_file():
        rgb=Pixels(p)
        try:
            assert checksum(p/'rgb.zst')==r['sha256']
            views=np.stack([rgb[k] for k in range(len(rgb))])
            assert views.shape==(r['n'],3,240,320,3)
        finally:rgb.close()
        with np.load(p/'execution.npz',allow_pickle=False) as z:
            assert len(z['act'])==r['n']and len(z['w'])==r['n']+1
            with (f.with_suffix('.tmp')).open('wb')as dst:
                np.savez_compressed(dst,rgb=views,meta=json.dumps(r,ensure_ascii=False),**{k:z[k]for k in z.files})
            f.with_suffix('.tmp').replace(f)
    return (f.name,dict(key=key,n=r['n'],size=f.stat().st_size,sha256=checksum(f),seed=r['seed']))
def main(which=PAIRS):
    os.nice(10);OUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(2)as threads:
        tasks=[(t,i,k)for t in which for i,k in enumerate(PAIRS[t])]
        data=dict(x for x in threads.map(pack,tasks)if x is not None)
    if not data:return print('pending')
    old=OUT/'links.json'
    entries=read(old)if old.exists()else {}
    entries.update(data)
    t=old.with_suffix('.tmp');t.write_text(json.dumps(entries,indent=1));t.replace(old)
    print(len(entries),list(entries))
if __name__=='__main__':main([int(k)for k in sys.argv[1:]]or PAIRS)
