"""Independent CPU re-admission using issued commands. Record physical divergence on all failed conversions."""
import os,sys,traceback,contextlib,subprocess,fcntl
from pathlib import Path
import numpy as np
from recoverwide import H,X,D,pack,digest,save,read,load
from recoverwide_action import aligned

def summarize(t,a):
    w=a['w'][:,:-2];q=a['q'];z=w[:,:,2]-w[0,:,2];hi=z.max(0)
    if t==0:stage='no_lift'if hi[0]<.033 else 'below_table'if z[-1,0]<-.1 else 'high_closed'if z[-1,0]>.15 and q[-1,6]<.5 else 'carry_or_release'
    if t==1:stage='no_lift'if hi[0]<.033 else 'before_center'if w[:,0,0].max()<0 else 'handover_or_place'
    if t==2:
        near=(abs(w[:,0]-w[:,1]).sum(1)<.15)&(z[:,0]>0)
        stage='low_can'if hi[0]<.1 else 'not_near_basket'if not near.any()else 'basket_low'if hi[1]<.033 else 'lift_or_hold'
    if t==3:stage='first_low'if hi[0]<.05 else 'second_low'if hi[1]<.05 else 'box_up'if hi[2]>.05 else 'transport_or_release'
    if t==4:stage='scanner_low'if hi[0]<.033 else 'object_low'if hi[1]<.033 else 'lost_object'if min(z[-1,:2])<.033 else 'alignment_or_hold'
    return dict(stage=stage,peak_mm=[round(1000*float(v),2)for v in hi],close=[first(q[:,k]<.5)for k in (6,13)],
                end_mm=[round(1000*float(v),2)for v in z[-1]])
def first(arr):
    ix=np.flatnonzero(arr)
    return int(ix[0]) if len(ix)else None
def check(r,arms,fk,encode):
    from xpolicy import decode
    import arm183
    k=r['key'];t=r['t'];s=r['seed'];cut=r['cut'];n=r['n']
    src=D/'candidate'/(k+'.npz');path=D/'candidate'/(k+'-plans.npz')
    if not src.exists():src=D/'frames'/k/'execution.npz';path=src.parent/'plans.npz'
    buf=load(src);q=buf['q'];a=buf['act'];ee=buf['ee']
    plans=load(path)if len(ee)else {}
    row=pack.sim.bank(t)['by_seed'][str(s)]
    assert row['text']==r['text'] and row['episode_info']==r['params']
    assert digest(a)==r['control']and digest(a[cut:])==r['suffix']and np.array_equal(a[len(ee):],buf['suffix'])
    state,target=aligned(r,buf,fk,encode,'issued')
    issued=read(D/'issued'/(k+'.json'))
    assert digest(state)==issued['observed']and digest(target)==issued['encoded']
    # Replay exactly the selected suffix appended after the verified physical prefix.
    ref,res=pack.replay(t,s,row,ee,a[len(ee):],plans,validate=buf)
    assert res['ok']and res['stable'] and res['n']==n and res['error']<1e-5
    assert digest(encode(fk.ee(ref['q'][cut:n])))==issued['observed']
    features=np.vstack([state[0],target])
    pair=features.reshape(-1,2,10)
    command=np.vstack([q[cut],a[cut:]]).reshape(-1,2,7)
    angles=command[1:,:,:6]
    lo,hi=[np.stack([getattr(arm,name)for arm in arms])for name in ('lo','hi')]
    excess=np.maximum(0,np.maximum(angles-hi,lo-angles))
    vel=np.diff(command[:,:,:6],axis=0)
    delta=np.linalg.norm(np.diff(pair[:,:,:3],axis=0),axis=2)
    pose=fk.ee(np.vstack([q[cut],a[cut:]])).reshape(-1,2,8)
    ang=np.degrees(2*np.arccos(np.clip(abs(np.sum(pose[1:,:,3:7]*pose[:-1,:,3:7],axis=-1)),0,1)))
    result=dict(t=t,seed=s,key=k,cut=cut,n=n,source=r['prefix_type'],control=r['control'],action_hash=issued['encoded'],
        physical=res,peak_joint=float(abs(vel).max()),joint_limit_excursion=float(excess.max()),
        xyzw_step_mm=float(delta.max()*1000),angle_step_deg=float(ang.max()),
        start_delta_mm=float(delta[0].max()*1000),start_delta_deg=float(ang[0].max()),
        grip_min=float(target[:,[9,19]].min()),grip_max=float(target[:,[9,19]].max()),
        switches=(np.diff(pair[:,:,9]>.7,axis=0)!=0).sum(0).tolist())
    assert result['grip_min']>=0 and result['grip_max']<=1 and np.isfinite(target).all()
    bad=issued['binary']
    if not (bad['ok'] and bad['stable']):
        result['raw_scene']=summarize(t,ref)
        def repeat(cmd,expect=None):
            z,out=pack.replay(t,s,row,ee,np.vstack([a[len(ee):cut],cmd]),plans,strict=False)
            assert out['n']>cut
            err=max(float(np.max(abs(z[name][:cut+1]-buf[name][:cut+1])))for name in ('robot','w','q'))
            assert err<1e-5
            if expect is not None:
                assert digest(cmd)==expect['control']and all(out[key]==expect[key]for key in ('n','ok','stable'))
            size=min(len(z['w']),len(ref['w']))
            diff=np.linalg.norm(z['w'][:size]-ref['w'][:size],axis=2)*1000
            return dict(**out,control=digest(cmd),prefix_error=err,scene=summarize(t,z),
                        object_first_gt_5mm=first(diff[:,:-2].max(1)>5),tcp_first_gt_5mm=first(diff[:,-2:].max(1)>5),
                        max_object_drift_mm=float(diff[:,:-2].max()),max_tcp_drift_mm=float(diff[:,-2:].max()))
        ctrl,_=arm183.project(arms,q[cut].astype(float),decode(target).reshape(-1,2,8),pad=0.)
        result['binary']=repeat(ctrl,bad)
        delta=ctrl.reshape(-1,2,7)-command[1:]
        result['ik_jump_rad']=float(abs(delta[:,:,:6]).max())
        result['grip_changed']=int((abs(delta[:,:,6])>.01).any(axis=1).sum())
        # Round-trip the same issued X pose but decode opening continuously.
        ctrl[:,[6,13]]=1-target[:,[9,19]]
        result['continuous']=repeat(ctrl)
        # The physical command cast to training float32, without a second inverse solve.
        plain=a[cut:].astype('f4').astype(float)
        result['round']=repeat(plain)
    save(D/'quality'/(k+'.json'),result)
def worker(rank,n):
    import arm183,xdata
    from recoverwide_check import encoder
    os.nice(16);pack.init();fk=xdata.FK();encode=encoder();arms=arm183.load(xdata.KIN)
    def passed(r):
        v=read(D/'issued'/(r['key']+'.json'))['binary'];return bool(v['ok']and v['stable'])
    jobs=sorted(read(D/'frozen.json')['items'],key=passed)
    for r in jobs[rank::n]:
        if (D/'quality.stop').exists():return
        k=r['key']
        if (D/'quality'/(k+'.json')).exists():continue
        try:
            with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):check(r,arms,fk,encode)
            print('quality',k,flush=True)
        except Exception:
            print('error',k,flush=True);traceback.print_exc()
def main(n=7):
    from cpu import AP,B,cfg
    assert not cfg['CUDA_VISIBLE_DEVICES']and cfg['VK_DRIVER_FILES']=='/dev/null'
    with (D/'quality.lock').open('a+')as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (D/'quality').mkdir(exist_ok=True)
        ps=[]
        for i in range(n):
            with (D/f'quality-{i}.log').open('ab')as stream:
                ps.append(subprocess.Popen([AP,'-Bu',Path(__file__).resolve(),str(i),str(n)],cwd=B/'rpent',
                    env=dict(cfg,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                    stdin=subprocess.DEVNULL,stdout=stream,stderr=stream))
        print('workers',[p.pid for p in ps],flush=True)
        print('exit',[p.wait()for p in ps],flush=True)
        items=[read(D/'quality'/(r['key']+'.json'))for r in read(D/'frozen.json')['items']]
        assert len(items)==124
        save(D/'quality.json',dict(items=items))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:worker(*map(int,sys.argv[1:]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:main()
