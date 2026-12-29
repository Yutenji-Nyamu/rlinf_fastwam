"""Fixed-panel CPU replay with bounded waypoint additions. No training, queue, images or GPU."""
import os,sys,traceback,time,subprocess,contextlib,argparse
from pathlib import Path
import semantic186 as se
import semrepair186 as alt

OUT=se.H/'semfinal186'


def records():
    for i in range(48):
        for t,item in enumerate(se.panel()):
            s=item['cases'][i][0]
            p=se.OUT/f'{t}-{s}.json'
            orig=se.read(p)
            assert (orig['t'],orig['seed'],orig['scenes'])==(t,s,item['bank_sha256'])
            trial=orig['trials'].get('original',{})
            thin=se.H/'semthin186'/p.name
            good=thin.exists() and any(v['stable']for v in se.read(thin)['variants'].values())
            if trial.get('stable') and not good:
                yield orig,'base'
            rp=alt.OUT/p.stem/'result.json'
            if rp.exists():
                a=se.read(rp)
                if a.get('status')=='qualified':
                    yield a,'alternate'


def get_route(a,arms):
    t,s,mode=a['t'],a['seed'],a['source']
    sim=se.sim
    os.environ['SIM_TWIN_TASK']=sim.tasks[t]
    bank=sim.bank(t)
    row=bank['by_seed'][str(s)]
    assert bank['sha256']==a['scenes'] and a['task']==sim.tasks[t]
    if mode=='repair185':
        _,p=se.find(t,s)
    else:p=dict(alt.options(t,s,a['task']))[mode]
    if mode in ('native181','native_mid182'):
        (act,q,w),_=alt.load_native(t,s,row,a['scenes'],p)
    else:
        act,q,w=se.source(t,s,row,a['scenes'],mode,p)
    assert se.digest(act)==a['source_hash'] and a['trials']['original']['stable']
    raw=np.vstack([q[0],act]).astype(float)
    route=np.stack([se.arm183.poses(arms,u,pad=0.) for u in raw])
    route[...,7]=route[...,7].clip(0,1)
    return row,raw,w,route


def add(route,anchors):
    y=se.interp(route,anchors)
    # Compare translation and the effect of orientation at the TCP 12 cm away.
    dp=np.linalg.norm(route[...,:3]-y[...,:3],axis=-1)
    cos=np.abs((route[...,3:7]*y[...,3:7]).sum(-1)).clip(0,1)
    dr=0.24*np.sqrt(1-cos*cos)
    jaw=.06*np.abs(route[...,7]-y[...,7])
    err=np.stack([np.hypot(dp,dr),jaw],axis=-1)
    err[0]=0
    for h,f,k in anchors:
        err[k,h,int(f==2)]=0
    k,h,g=map(int,np.unravel_index(err.argmax(),err.shape))
    if err[k,h,g]<.001:return False
    for j in ([2] if g else [0,1]):
        anchors[h,j,k]='jaw_bend' if g else 'pose_bend'
    return True


def run(a,tag,arms):
    row,raw,w,route=get_route(a,arms)
    t,s=a['t'],a['seed']
    anchors=se.marks(raw,t)
    rec=dict(t=t,seed=s,source=a['source'],source_hash=a['source_hash'],tag=tag,n=len(route)-1,trials={})
    if tag=='alternate' and a['trials']['semantic']['stable']:
        rec.update(chosen='semantic',points=a['points'])
        return rec
    for (h,f,k),label in list(anchors.items()):
        if f==2 and label in ('grasp','release'):
            for j in [0,1]:anchors[h,j,k]=label+'_end'
    base=len({(h,k,f==2) for h,f,k in anchors})
    extra=0
    for budget in ([0,8,16] if tag=='alternate' else [8,16]):
        while extra<budget and add(route,anchors):extra+=1
        if budget and extra<=budget-8:break
        start=time.monotonic()
        y=se.interp(route,anchors)
        cmd,err=se.arm183.project(arms,raw[0],y[1:],pad=0.)
        r,tr,_=se.sim.replay(t,s,row,cmd,0,w)
        assert r['error']<=1e-5
        npose=sum(f==0 for _,f,_ in anchors)
        jaw=sum(f==2 for _,f,_ in anchors)
        assert npose+jaw==base+extra
        r.update(arm_times=npose,jaw=jaw,extra=extra,total=npose+jaw,
                 command_sha256=se.digest(cmd),max_ik_mm=float(1000*err[...,0].max()),
                 max_ik_rad=float(err[...,1].max()),wall=round(time.monotonic()-start,3),
                 lift_mm=np.round(1000*(tr['w'][:,:-2,2]-tr['w'][0,:-2,2]).max(0),1).tolist())
        label='extra'+str(budget)
        rec['trials'][label]=r
        if r['ok'] and r['stable']:
            rec.update(chosen=label,points=se.describe(route,anchors))
            break
    return rec


def target(a,tag):
    return OUT/tag/f"{a['t']}-{a['seed']}.json"


def worker(a):
    global np
    import numpy as np
    import rebuild,arm183
    from scipy.spatial.transform import Rotation,Slerp
    from sim_cpu79 import prepare_physics
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and os.environ.get('VK_DRIVER_FILES')=='/dev/null'
    se.np,se.sim,se.arm183,se.Rotation,se.Slerp=np,rebuild,arm183,Rotation,Slerp
    os.nice(10)
    prepare_physics()
    rebuild.init()
    arms=arm183.load(se.H/'x185/kinematics.npz')
    jobs=se.read(OUT/(a.tag+'.json'))
    errors=0
    for src,tag in jobs[a.lane::a.jobs]:
        if (OUT/'hold').exists():break
        dest=target(src,tag)
        if dest.exists():continue
        try:
            with open(os.devnull,'w') as log,contextlib.redirect_stdout(log):
                rec=run(src,tag,arms)
            se.save(dest,rec)
            print(tag,dest.name,rec.get('chosen','failed'),flush=True)
        except Exception:
            errors+=1
            traceback.print_exc()
    return int(bool(errors))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',choices=['base','alternate'],default='base')
    p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--lane',type=int)
    a=p.parse_args()
    assert __debug__ and 1<=a.jobs<=16
    if a.lane is not None:
        try:os._exit(worker(a))
        except BaseException:
            traceback.print_exc()
            os._exit(1)
    from cpu import AP,B,cfg
    jobs=[(src,tag)for src,tag in records() if tag==a.tag and not target(src,tag).exists()]
    if not jobs:return
    se.save(OUT/(a.tag+'.json'),jobs)
    env=dict(cfg,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    print('starting',a.tag,len(jobs),flush=True)
    procs=[subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),*sys.argv[1:],'--lane',str(i)],
                            cwd=B/'rpent',env=env) for i in range(min(len(jobs),a.jobs))]
    return int(any([p.wait() for p in procs]))


if __name__=='__main__':
    sys.exit(main())
