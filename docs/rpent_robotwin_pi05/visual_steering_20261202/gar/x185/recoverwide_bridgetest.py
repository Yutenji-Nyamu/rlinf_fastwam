"""Find smoother, same-scene corrections. This cannot overwrite frozen controls or launch a renderer."""
from pathlib import Path
import os,sys,subprocess,contextlib,traceback
from unittest.mock import patch
import numpy as np
from recoverwide import H,D,pack,load,read,save,digest
from recoverwide_cpu import paths
def one(r):
    from world182 import objects
    import semantic186 as sem,xdata,arm183
    from recoverwide_check import encoder
    from xpolicy import decode
    global arms,encode,fk
    if 'arms'not in globals():arms=arm183.load(xdata.KIN);encode=encoder();fk=xdata.FK()
    k=r['key'];t=r['t'];s=r['seed'];cut=r['cut'];n=r['n']
    src=D/'candidate'/(k+'.npz')
    if not src.exists():src=D/'frames'/k/'execution.npz'
    buf=load(src);base=buf['act'];ee=buf['ee'];assert digest(base)==r['control']
    bank=pack.sim.bank(t);row=bank['by_seed'][str(s)];sem.np=np;sem.sim=pack.sim
    names=objects[t] if t else ('object',)
    make=pack.sim.make
    def go(when,cmd,plans,check=None):
        xyz=[]
        def monitor(*args,**kw):
            ep=make(*args,**kw);task=ep.task
            tracked=[getattr(task,name)for name in names]
            wrapped=task.check_success
            def record(*args,**kw):
                if task.take_action_cnt-1>=when and not task.eval_success:
                    xyz.append([obj.get_pose().p.copy()for obj in tracked])
                return wrapped(*args,**kw)
            task.check_success=record
            return ep
        with patch.object(pack.sim,'make',monitor):
            z,result=pack.replay(t,s,row,ee[:when],cmd[len(ee[:when]):],plans,strict=check is not None,validate=check)
        assert result['n']>when and len(xyz)
        peak=1000*np.linalg.norm(np.diff(np.array(xyz),axis=0),axis=2).max()
        drift=max(float(np.max(abs(z[a][:when+1]-buf[a][:when+1])))for a in ('robot','w','q'))
        assert drift<1e-5,(k,drift)
        return z,dict(**result,peak_mm=float(peak),prefix_error=drift)
    def donors():
        tag,folder=sem.find(t,s)
        if tag!='missing':yield tag,folder
        for step,ch in ((180000,5),(177500,5),(200000,5),(177500,7),(177500,8),(177500,6)):
            loc=H/'joint/scores'/str(step)/str(t)/str(ch)/str(s)
            info=read(loc/'result.json')
            if loc!=folder and info['success']:yield f'pi{step}-{ch}',loc
    def make_trials():
        found=list(donors())
        for c,span in [(min(cut,30),18),(min(cut,16),24),(min(cut,5),16),(min(cut,42),15)]:
            for tag,folder in found:
                b,q,w=sem.source(t,s,row,bank['sha256'],tag,folder)
                if len(b)<c+span or len(base)<c+span:continue
                act=b.astype(float).copy();act[:c]=base[:c];j=slice(c,c+span)
                v=pack.sim.ramp(np.arange(1,span+1)/span)[:,None]
                act[j]=base[j]*(1-v)+v*act[j]
                yield tag,c,span,act
    trials=[];best=None
    out=D/'alternative'/'candidate';out.mkdir(exist_ok=True,parents=True)
    key=k+'-smooth'
    cnt=0
    for tag,when,span,cmd in make_trials():
        plans=paths(t,s,when) if len(ee)else {}
        z,rec=go(when,cmd,plans)
        detail=dict(donor=tag,cut=when,span=span,**rec)
        trials.append(detail)
        if rec['ok'] and rec['stable']and rec['peak_mm']<10:
            cmd=cmd[:rec['n']]
            peak=1000*np.linalg.norm(np.diff(z['w'][when:,-2:,:],axis=0),axis=2).max()
            reach=np.abs(np.diff(z['q'][when:,[0,1,2,3,4,5,7,8,9,10,11,12]],axis=0)).max()
            detail.update(tcp_mm=float(peak),dq_max=float(reach))
            if peak<95 and reach<.73:
                goal=encode(fk.ee(cmd[when:]));ctrl,_=arm183.project(arms,z['q'][when].astype(float),decode(goal).reshape(-1,2,8),pad=0.)
                _,alt=go(when,np.vstack([cmd[:when],ctrl]),plans)
                detail.update(x_round=alt)
                rank=(int(alt['ok'] and alt['stable']and alt['peak_mm']<10),-rec['peak_mm'])
                if best is None or best['rank']<rank:
                    zz,res=go(when,cmd,plans,check=z)
                    assert res['error']==0 and res['stable'] and res['ok']and res['peak_mm']==rec['peak_mm']
                    best=dict(rank=rank,chosen=detail,control=digest(cmd),check=res)
                    rr=dict(r,key=key,cut=when,n=len(cmd),stop=len(cmd),starts=list(range(when,len(cmd))),
                        control=digest(cmd),mode='early_bridge',branch='alternative/'+k,teacher=tag,
                        teacher_used=True,original_error=None,prefix_type='recaptured'if len(ee)else'alternate_ik',
                        events=pack.sim.events(z['q'],t),prefix=digest(ee[:when]if len(ee)else cmd[:when]),
                        suffix=digest(cmd[when:]),cpu_drift=0.,dq_max=float(reach),peak0_mm=float(1000*(z['w'][:,0,2]-z['w'][0,0,2]).max()))
                    if len(ee):
                        raw=load(H/'native186/scores'/str(t)/'5'/str(s)/'tape.npz');ref=raw['states'][:when+1]
                        err=max(float(abs(z['q'][:when+1]-ref[:,:14]).max()),float(abs(z['robot'][:when+1]-ref[:,14:]).max()),float(abs(z['w'][:when+1,:-2]-raw['world'][:when+1]).max()))
                        rr.update(original_error=err,prefix_type='original'if err<1e-5 else'recaptured')
                    np.savez_compressed(out/(key+'.npz'),**z,act=cmd,ee=ee[:when],suffix=cmd[len(ee[:when]):])
                    if len(ee):np.savez_compressed(out/(key+'-plans.npz'),**plans)
                    save(out/(key+'.json'),rr)
                    cnt+=1
        save(D/'bridgetest'/(k+'.partial'),dict(key=k,best=best,trials=trials))
        print(k,detail,flush=True,file=sys.__stdout__)
        if best and (best['rank'][0] or len(trials)>=6):break
        if len(trials)>=12:break
    save(D/'bridgetest'/(k+'.json'),dict(key=k,best=best,trials=trials))
def worker(rank,n,cases):
    from recoverwide_impulse import rows
    os.nice(8);pack.init()
    jobs={x['key']:x for x in rows()}
    for k in cases[rank::n]:
        if (D/'bridgetest'/(k+'.json')).exists():continue
        r=jobs[k]
        with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):one(r)
        print(r['key'],flush=True)
def main(cases):
    from cpu import AP,B,cfg
    assert not cfg['CUDA_VISIBLE_DEVICES']and cfg['VK_DRIVER_FILES']=='/dev/null'
    assert cases and all(k.startswith(('xrecover186-','repair185-')) and '/'not in k for k in cases)
    (D/'bridgetest').mkdir(exist_ok=True)
    n=min(4,len(cases))
    ps=[]
    for i in range(n):
        with (D/f'bridgetest-{i}.log').open('ab')as stream:
            ps.append(subprocess.Popen([AP,'-Bu',Path(__file__).resolve(),'worker',str(i),str(n),*cases],cwd=B/'rpent',
                env=dict(cfg,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                stdin=subprocess.DEVNULL,stdout=stream,stderr=stream))
    print('workers',[p.pid for p in ps],flush=True)
    print('exit',[p.wait()for p in ps],flush=True)
    items=[read(src) for src in sorted((D/'bridgetest').glob('*.json'))]
    save(D/'bridgetest.json',dict(items=items))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='worker':
        try:worker(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:]);os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:main(sys.argv[1:])
