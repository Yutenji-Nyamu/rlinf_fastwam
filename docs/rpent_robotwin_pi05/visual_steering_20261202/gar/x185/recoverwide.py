"""Independent RT2 recovery supplement. No writes to any running training pool."""
from pathlib import Path
import os,sys,hashlib,json,time,contextlib,traceback,subprocess
import numpy as np
import xremedy186_pack as pack
from semantic186 import H,read,save,digest
from xremedy186_pack import OUT,X,G,M,B,CASES,key
D=H/'recoverwide'
load=lambda f:dict(np.load(f,allow_pickle=False))
def init():
    global failures
    failures={(r['t'],r['seed']):r for r in read(OUT/'failuremap186.json')['rows']if not r['x']}
    assert len(failures)==124
def common(t,s,cut,n,branch,kind,mode,control,err):
    f=failures[t,s]
    return dict(key=key(t,s),t=t,seed=s,episode=s,cut=cut,n=n,stop=n,valid=True,success=True,stable=True,
                branch=branch,mode=mode,prefix_type=kind,original_error=err,failure=f['stage'],trigger=f['stage'],
                ref=branch,control=control,style='recovery',info_ok=True,source='replayed',starts=list(range(cut,n)))
def commands(v):
    k=len(v['ee'])
    return np.concatenate([v['q'][1:k+1].astype(float),v['act'].astype(float)],0)
def reuse():
    init()
    orig=pack.DEST
    assert read(orig/'reader-3/verified.json')['complete']
    rows=[]
    for t,s,branch in CASES:
        k=key(t,s);src=orig/'frames'/k;dest=D/'frames'/k
        dest.mkdir(parents=True,exist_ok=True)
        r=read(src/'pass.json')
        assert r['success'] and r['stable'] and r['key']==k and r['render_drift']==0
        v=load(src/'execution.npz')
        cmd=commands(v)
        for name in ('rgb.zst','views.npy','offsets.npy','q.npy','plans.npz','xlabels.npz'):
            if not (dest/name).exists():os.link(src/name,dest/name)
            assert os.path.samefile(src/name,dest/name)
        if not (dest/'execution.npz').exists():
            v['suffix']=v['act'];v['act']=cmd
            np.savez_compressed(dest/'execution.npz',**v)
        rec=common(t,s,r['cut'],r['n'],branch,'original','native_mix',digest(cmd),r['original_error'])
        for name in ('task','params','text','events','frames','bytes','sha256','spp','prefix','suffix','projected'):
            rec[name]=r[name]
        rec.update(drift=0.,folder=str(dest),control_space='ee_then_qpos')
        save(dest/'pass.json',rec);rows.append(rec)
    save(D/'seed.json',dict(items=rows,starts=sum(len(r['starts'])for r in rows),independent=True))
    print('reused',len(rows),flush=True)
if __name__=='__main__'and sys.argv[1:] == ['seed']:reuse()
