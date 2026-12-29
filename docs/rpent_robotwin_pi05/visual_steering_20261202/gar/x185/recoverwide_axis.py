"""Paired CPU physical control on all 48 scanner scenes, fixed X commands, current signals only.
The trigger never uses a later success label. The sensor is the privileged scanner functional point.
"""
from pathlib import Path
from recoverwide import D,H,pack,read,save,digest
from semantic186 import panel
import os,sys,traceback,contextlib,subprocess
import numpy as np
from scipy.spatial.transform import Rotation
from collections import Counter
from variant182 import lift
from recovery182 import bridge

def error(ray,item):
    return ray[:3]-.04*Rotation.from_quat(np.roll(ray[3:],-1)).apply([0,0,-1.])-item

class AxisCheck:
    def __init__(self,origin,arms,wait,near_until=0):
        self.z0=origin[:2,2].copy(); self.scanner=int(origin[0,0]>0)
        self.arms=arms;self.first=None;self.history=[];self.wait=wait;self.near_until=near_until
    def step(self,j,q,w,ray):
        assert len(self.history)==j
        delta=error(ray,w[1]);gap=float(np.linalg.norm(delta));self.history.append(gap)
        if (q[[6,13]]>=.2).any()or((w[:2,2]-self.z0)<=.033).any():return
        if self.first is None:self.first=j
        if j<self.first+self.wait or j<8:return
        # Respect the same progress test as preview182. If already improving, keep going.
        limit=.12 if j<self.first+self.near_until else .21
        if not .008<gap<limit or self.history[j-8]-gap>.01:return
        end=q.copy()
        try:
            for k in range(2):
                idx=slice(7*k,7*k+6)
                end[idx]=lift(self.arms[k],q[idx],delta*(-.45 if self.scanner==k else .55))
        except ValueError:return
        end[[6,13]]=0
        size=max(12,int(np.ceil(np.max(abs(end-q))/.032)))
        return np.vstack([bridge(q,end,size),np.tile(end,(8,1))]),dict(cut=j,first=self.first,
            gap_mm=round(gap*1000,3),delta_mm=(delta*1000).round(3).tolist(),duration=size)

def one(s,arms):
    import arm183
    sim=pack.sim
    t=4;os.environ['SIM_TWIN_TASK']=sim.tasks[t]
    p=H/'native186/scores/4/5'/str(s);meta=read(p/'result.json')
    b=sim.bank(t);row=b['by_seed'][str(s)]
    assert meta['seed']==s and meta['scenes']==b['sha256']and meta['text']==row['text']
    with np.load(p/'tape.npz')as f:st,u,w=[f[k]for k in ('states','commands','world')]
    for k,x in [('states',st),('commands',u),('world',w)]:assert digest(x)==meta['hashes'][k]
    a,_=arm183.project(arms,st[0,:14],u.reshape(-1,2,8),pad=0.)
    stored=read(H/'x186/servo'/f'4-{s}.json')
    orig=np.concatenate([w,st[:,None,26:29],st[:,None,33:36]],axis=1)
    base,x,rays=sim.replay(t,s,row,a,0,orig,True)
    assert base['error']<1e-5 and all(base[k]==stored[k]for k in ('n','ok','stable'))
    out=dict(seed=s,raw=meta['success'],base=base,commands=digest(a))
    ep=sim.make(t,s,row['episode_info'])
    try:
        links=[sim.Arm(ep.task.robot,v)for v in ('left','right')]
        limit=ep.task.step_lim
    finally:sim.close(ep)
    memo={}
    for wait in (8,160):
        watch=AxisCheck(x['w'][0],links,wait)
        field='wait'+str(wait)
        out[field]=dict(edit=False,**base)
        for j,ray in enumerate(rays):
            result=watch.step(j,x['q'][j],x['w'][j],ray)
            if result is None:continue
            suffix,tag=result
            if j+len(suffix)>limit:break
            ctrl=np.vstack([a[:j],suffix]);h=digest(ctrl)
            assert np.array_equal(ctrl[:j],a[:j])
            if h not in memo:
                r,y,_=sim.replay(t,s,row,ctrl,j,x['w'],True)
                assert r['error']==0 and np.array_equal(x['q'][:j+1],y['q'][:j+1])
                if r['ok']and r['stable']:
                    check,rep,_=sim.replay(t,s,row,ctrl,j,x['w'],True)
                    assert check==r and all(np.array_equal(y[k],rep[k])for k in y)
                    np.savez_compressed(D/'axis'/(str(s)+'-'+str(j)+'.npz'),**y)
                memo[h]=r
            out[field]=dict(edit=True,**tag,**memo[h],control=h)
            break
    save(D/'axis'/f'{s}.json',out)
    return out

def worker(rank,n):
    import arm183
    os.nice(17);pack.init()
    arms=arm183.load(H/'x185/kinematics.npz')
    for s,*_ in panel()[4]['cases'][rank::n]:
        if (D/'axis.stop').exists():break
        if (D/'axis'/f'{s}.json').exists():continue
        try:
            with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):r=one(s,arms)
            print('axis',s,r['base']['ok'],r['wait8']['ok'],r['wait160']['ok'],flush=True)
        except Exception:
            print('error',s,flush=True);traceback.print_exc()
def main(n=5):
    from cpu import AP,B,cfg
    assert cfg['CUDA_VISIBLE_DEVICES']==''and cfg['VK_DRIVER_FILES']=='/dev/null'
    (D/'axis').mkdir(exist_ok=True)
    ps=[]
    for i in range(n):
        with (D/f'axis-{i}.log').open('ab')as stream:
            ps.append(subprocess.Popen([AP,'-Bu',Path(__file__).resolve(),str(i),str(n)],cwd=B/'rpent',
                env=dict(cfg,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                stdin=subprocess.DEVNULL,stdout=stream,stderr=stream))
    print('workers',[p.pid for p in ps],flush=True)
    print('exit',[p.wait()for p in ps],flush=True)
    items=[read(D/'axis'/f'{s}.json')for s,*_ in panel()[4]['cases']]
    assert len(items)==48
    save(D/'axis.json',dict(items=items))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:worker(*map(int,sys.argv[1:]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:main()
