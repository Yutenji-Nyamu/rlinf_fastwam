"""Extend the existing checked B4 inference path to the new GAR 159 result directory."""
from pathlib import Path
import os,sys,time,hashlib,json,subprocess
from types import SimpleNamespace
import torch
from switch155 import M,G,B,read,write
from run152 import PY,ENV,JOBS
import arm159
OUT=G/'handoff163'
F=G/'eval155ext'/'width152.py'
def sha(b):return hashlib.sha256(b).hexdigest()
def test(s):
    a={}
    exec(compile(s,F,'exec'),a)
    cases=0
    for path in ('style-selection152','style-selection159','one-selection149b'):
        for n in (1,2,4,5,8,12,16):
            for mismatch in (False,True):
                x=torch.arange(16*50*14).view(16,50,14).float()
                svc=SimpleNamespace(metrics=Path(path)/'runtime'/'batches.jsonl')
                def fn(net,obs,z,goals,bits):
                    return z+(11 if mismatch and len(z)==4 else 0)
                for i in range(67):
                    rr=[{} for j in range(n)]
                    val,width=a['predict'](svc,fn,None,x,x,x,x,n,7,[{}]*n,rr)
                    assert torch.equal(val[:n],x[:n])
                    active=n<=4 and path.startswith('style-')
                    expected=[16] if not active or (mismatch and i>0) else [16,4] if i<24 or i%64==0 else [4]
                    assert width==expected,(i,width,expected,n,path)
                    cases+=1
    return cases
def main():
    torch.set_num_threads(1)
    q=read(G.parents[1]/'queue.json')
    assert q['stage']=='gar159_capture_resume' and q['pid']==read(OUT/'saved.json')['controller']
    assert not (JOBS/'gar159-one').exists()
    state=read(M/'queue159.json')
    assert state['source']==arm159.payload()
    src=F.read_bytes()
    assert sha(src)=='a47e91bf6d721f0849c7db006683413d77af5a2ff61cea5722d43cceeefceca0'
    assert F.resolve()==F
    old=b"route='style-selection152' in Path(service.metrics).parts"
    new=b"route=any(d in Path(service.metrics).parts for d in ('style-selection152','style-selection159'))"
    assert src.count(old)==1
    data=src.replace(old,new)
    n=test(data)
    print('CPU checks',n,flush=True)
    if sys.argv[1]!='start':return
    snap=OUT/'source159.before-width.json'
    assert not snap.exists()
    write(snap,state)
    (OUT/'width152.before').write_bytes(src)
    try:
        write(F,data.decode())
        assert F.read_bytes()==data
        payload=arm159.payload()
        assert {k for k in payload if payload[k]!=state['source'][k]}=={'eval155ext/width152.py'}
        control=dict(state,source=payload)
        write(M/'queue159.json',control)
        assert read(M/'queue159.json')['source']==arm159.payload()
        info=dict(old=sha(src),new=sha(data),cpu_checks=n,production_rechecks=True)
        write(OUT/'width.json',info)
        print(info,flush=True)
    except BaseException:
        write(F,src.decode())
        write(M/'queue159.json',state)
        raise
if __name__=='__main__':main()
