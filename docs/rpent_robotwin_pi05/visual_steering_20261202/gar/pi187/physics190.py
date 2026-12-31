"""Replay previously blocked short actions using the original RT2 command prefix. Record endpoint observations only."""
from pathlib import Path
import os,sys,subprocess,json
from budgetslice188 import job,W
dest=W/'short190'
def work(slot):
    import numpy as np,xremedy186_pack as pack,rebuild
    from unittest.mock import patch
    from budget_breakdown189 import A
    from trial190 import short
    original=rebuild.init
    held=[]
    def keep():
        held.append(original())
        return held[0]
    os.nice(14)
    with patch.object(rebuild,'init',keep):pack.init()
    d=A/'v2/serial187/learn188-matrix'
    i=0
    for key in job.read(d/'keys.json'):
        root=d/key
        result=job.read(root/'result.json')
        t,s=result['t'],result['seed']
        with np.load(root/'executed.npz') as a:
            states=a['states'];world=a['world'];actions=a['commands']
        for j,h in enumerate(result['history']):
            if h['asked']['decision']!='direct' or h.get('direct'):continue
            u=h['start']
            corrected=short(states[u],h['asked']['edits'],True)
            if corrected is None:continue
            i+=1
            if (i-1)%2!=slot:continue
            f=dest/f'{t}-{s}-{j+1}.json'
            if f.exists():continue
            motion,n,_,adj=corrected
            row=pack.sim.bank(t)['by_seed'][str(s)]
            act=np.concatenate([actions[:u],motion[:n]]).astype(float)
            data,res=pack.replay(t,s,row,np.empty((0,16)),act,{},strict=False)
            gap=float(np.max(np.abs(data['w'][:u+1,:2]-world[:u+1,:2])))if res['n']>=u else None
            job.save(f,dict(t=t,s=s,call=j+1,start=u,n=n,actual=int(res['n']-u),prefix_error=gap,
                    refined=any(v.get('refined') for v in adj),official_at_cut=bool(res['ok'])))
    os._exit(0)
if __name__=='__main__':
    if len(sys.argv)>1:work(int(sys.argv[1]))
    from cpu import AP,B,cfg
    env=dict(cfg,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    assert env['VK_DRIVER_FILES']=='/dev/null'
    dest.mkdir(exist_ok=True)
    ps=[subprocess.Popen([AP,'-Bu',__file__,str(i)],cwd=B/'rpent',env=env,stdin=subprocess.DEVNULL)for i in range(2)]
    print([p.wait()for p in ps],len(list(dest.glob('*.json'))),flush=True)
