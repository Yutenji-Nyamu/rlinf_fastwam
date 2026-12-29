"""Physical handover test. One shared alert and one expert handoff on current observations.
X uses the numerical-IK control arm. pi uses the recorded joint commands.
"""
import os,sys,contextlib,traceback,subprocess
from pathlib import Path
from recoverwide import H,D,read,save,digest,pack
from semantic186 import panel
import numpy as np
from recovery182 import bridge
from teacher import warp,experts
def alert(q,w):
    # Same displacement threshold as recovery185/signals. Return only the first visible alarm.
    first=None
    for i in range(len(q)):
        if first is None and q[i,6]<.50:first=i
        if (first is None or first==i)and np.linalg.norm(w[i,0,:2]-w[0,0,:2])>.02:return i,'push'
        if first is not None and i==first+40:
            if max(w[first:i+1,0,2])-w[0,0,2]<.033:return i,'empty'
            break
    return None,None

def trial(s,mode,arms,library):
    import arm183
    sim=pack.sim;t=1;os.environ['SIM_TWIN_TASK']=sim.tasks[t]
    b=sim.bank(t);row=b['by_seed'][str(s)]
    if mode=='x':
        p=H/'native186/scores/1/5'/str(s)
        with np.load(p/'tape.npz')as z:u,w,st=(z[k]for k in ('commands','world','states'))
        a,_=arm183.project(arms,st[0,:14],u.reshape(-1,2,8),pad=0.)
        original=np.concatenate((w,st[:,None,26:29],st[:,None,33:36]),axis=1)
        prior=read(H/'x186/servo'/f'1-{s}.json')
    else:
        p=sim.folder(t,s);a,_,original=sim.tape(t,s)
    raw=read(p/'result.json')
    assert raw['scenes']==b['sha256']and raw['text']==row['text']and raw['seed']==s
    if mode=='x':
        for key,x in [('commands',u),('world',w),('states',st)]:assert digest(x)==raw['hashes'][key]
    base,x,_=sim.replay(t,s,row,a,0,original)
    if mode=='x':assert all(prior[k]==base[k]for k in ('n','ok','stable'))
    else:
        assert raw['success']==base['ok']and raw['steps']==base['n']
        assert np.max(abs(x['w']-original))<1e-5
    out=dict(seed=s,source=mode,raw=raw['success'],commands=digest(a),base=base,
             unchanged=base,retarget=base)
    cut,reason=alert(x['q'],x['w'])
    if cut is None:return out
    assert alert(x['q'][:cut],x['w'][:cut])==(None,None)
    assert alert(x['q'][:cut+1],x['w'][:cut+1])==(cut,reason)
    out.update(cut=cut,reason=reason)
    # Reopen and retreat to the same anterior wrist target that worked in the 24 retarget study.
    # Build the rest from the new measured object position, not from a future task state.
    retreat=min(cut-4,27)
    if retreat<1:return out
    start=x['q'][cut].astype(float);end=x['q'][retreat].astype(float);end[6]=1.
    first=bridge(start,end,max(10,int(np.ceil(np.abs(start-end).max()/.03))))
    lead=np.vstack([a[:cut],first])
    control,now,_=sim.replay(t,s,row,lead,cut,x['w'])
    assert control['error']==0 and not control['ok']and np.array_equal(now['q'][:cut+1],x['q'][:cut+1])
    pose=now['w'][-1,:2]
    ep=sim.make(t,s,row['episode_info'])
    try:links=[sim.Arm(ep.task.robot,v)for v in ('left','right')]
    finally:sim.close(ep)
    def rank(item):
        delta=pose-item[2][:2]
        return np.linalg.norm(delta[0])+.35*np.linalg.norm(delta[1])
    meta,orig,origin=min(library,key=rank)
    tag=meta['seed']
    at=meta['runs'][0][0][0]-1;release=meta['runs'][1][-1][0]-1
    diff=pose-origin[:2];off=21
    out.update(donor=tag,back=retreat,shift_mm=(1000*diff).round(2).tolist())
    for name in ('unchanged','retarget'):
        z=orig.copy()
        try:
            if name=='retarget':z[:,:6]=warp(links[0],z[:,:6],18,at-8,at+68,diff[0])
            if np.linalg.norm(diff[1])>.012:
                z[:,7:13]=warp(links[1],z[:,7:13],release-52,release-8,len(z),diff[1])
        except ValueError:
            out[name]=dict(base,skip='unreachable')
            continue
        trans=bridge(end,z[off],max(12,int(np.ceil(np.abs(end-z[off]).max()/.035))))
        ctrl=np.vstack([lead,trans,z[off+1:]])
        res,y,_=sim.replay(t,s,row,ctrl,len(lead),now['w'])
        assert res['error']==0 and np.array_equal(y['q'][:len(lead)+1],now['q'])
        if res['ok'] and res['stable']:
            r2,v,_=sim.replay(t,s,row,ctrl,len(lead),now['w'])
            assert res==r2 and all(np.array_equal(v[key],y[key])for key in v)
            np.savez_compressed(D/'handover'/(mode+'-'+str(s)+'-'+name+'.npz'),**y)
        out[name]=dict(res,control=digest(y['act']),peak_mm=float((y['w'][:,0,2]-y['w'][0,0,2]).max()*1000))
    return out

def worker(rank,n):
    import arm183
    os.nice(18);pack.init();library=experts(1)
    arms=arm183.load(H/'x185/kinematics.npz')
    for s,*_ in panel()[1]['cases'][rank::n]:
        for mode in ('x','pi'):
            if (D/'handover.stop').exists():return
            file=D/'handover'/(mode+'-'+str(s)+'.json')
            if file.exists():continue
            try:
                with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):r=trial(s,mode,arms,library)
                save(file,r)
                print('handover',mode,s,r.get('reason'),r['base']['ok'],r['retarget']['ok'],flush=True)
            except Exception:
                print('error',mode,s,flush=True);traceback.print_exc()
def main(n=4):
    from cpu import AP,B,cfg
    assert cfg['CUDA_VISIBLE_DEVICES']==''and cfg['VK_DRIVER_FILES']=='/dev/null'
    (D/'handover').mkdir(exist_ok=True)
    ps=[]
    for i in range(n):
        with (D/f'handover-{i}.log').open('ab')as stream:
            ps.append(subprocess.Popen([AP,'-Bu',Path(__file__).resolve(),str(i),str(n)],cwd=B/'rpent',
                env=dict(cfg,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                stdin=subprocess.DEVNULL,stdout=stream,stderr=stream))
    print('workers',[p.pid for p in ps],flush=True)
    print('exit',[p.wait()for p in ps],flush=True)
    rows=[read(D/'handover'/(mode+'-'+str(s)+'.json'))for s,*_ in panel()[1]['cases']for mode in ('x','pi')]
    assert len(rows)==96
    save(D/'handover.json',dict(items=rows))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:worker(*map(int,sys.argv[1:]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:main()
