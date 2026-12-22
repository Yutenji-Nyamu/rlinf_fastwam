"""Replay the same 34 expert initial states under a shared, phase-dependent clock."""
from pathlib import Path
import numpy as np
import contextlib,gc,io,json,sys,os
H=Path(__file__).resolve().parent
def remap(q,events,mode,factor=1):
    updates={};spans={}
    for before,after in [('approach','pick'),('front','align')]:
        l,r=events[before]
        change=round((r-l+1)*.17*factor) if mode!='original' else 0
        updates[before]=-change
        if mode=='careful':updates[after]=change
    clock=[];last=0
    for key,(start,stop) in sorted(events.items(),key=lambda a:a[1][0]):
        lo=start-1; n=stop-lo
        assert lo>=last and n>0
        clock.extend(range(last,lo))
        k=n+updates.get(key,0)
        spans[key]=(len(clock),len(clock)+k)
        if k==n:clock.extend(range(lo,stop))
        else:
            t=np.arange(k,dtype=float);u=t/(k-1)
            # Bound the sinusoid for strong stretching. The local slope stays positive.
            blend=min(1.,.94*(n-1)/max(abs(n-k),1))
            if factor<=1:
                clock.extend(lo+t+(n-k)*(u-np.sin(2*np.pi*u)/(2*np.pi)))
            else:
                clock.extend(lo+(n-1)*u-(n-k)*blend*np.sin(2*np.pi*u)/(2*np.pi))
        last=stop
    clock.extend(range(last,len(q)))
    assert np.all(np.diff(clock)>0)
    a=np.stack([np.interp(clock,np.arange(len(q)),col)for col in q.T],1)
    for key in ['close','grab','release','pull','lift','across','place']:
        l,r=events[key];s,e=spans[key]
        assert np.array_equal(q[l-1:r],a[s:e])
    return a,spans
def run(sim,seed,q,spans):
    ep=sim['restore'](seed);task=ep.task
    touch=sim['touched'](task,[task.object,task.cabinet])
    def tcp():
        state=ep.env._robot_state(ep.sub)
        return np.r_[state['left_tcp_pose'][:3],state['right_tcp_pose'][:3]]
    xyz=[tcp()]; ct=[]; obj=[]
    for a in q:
        task.take_action(a.copy(),action_type='qpos')
        xyz.append(tcp());ct.append(int(touch()[0,0]));obj.append(sim['points'](task).ravel().copy())
        if task.eval_success:break
    vel=np.diff(xyz,axis=0)
    report={'success':bool(task.eval_success),'steps':len(vel),'planned':len(q),'first_touch':next((i+1 for i,c in enumerate(ct)if c),None)}
    for j,k in enumerate(['approach','pick','front','align']):
        s,e=spans[k]; v=vel[s:e,:3] if j<2 else vel[s:e,3:]
        report[k]=[e-s,round(1000*np.linalg.norm(v,axis=-1).mean(),4)]
    report['end_mm']=np.round(1000*obj[-1],2).tolist()
    return report
if __name__=='__main__':
    from cabinet_preview75 import api
    sim=api();data=np.load(H/'retimeinput151.npz')
    info=json.loads((H.parent/'train149a/mix143.json').read_bytes())['all']
    pairs=json.loads((H/'paired136.json').read_bytes())['rows']
    for row in pairs[int(sys.argv[2])::int(sys.argv[3])]:
        i=row['episode'];seed=row['seed'];out={'episode':i,'seed':seed}
        for style in ('original','fast','careful'):
            for f in (1,.5):
                q,s=remap(data[str(i)],info[i]['events'],style,f)
                with contextlib.redirect_stdout(io.StringIO()):r=run(sim,seed,q,s)
                out[style if f==1 else style+'_half']=r
                if r['success'] or style=='original':break
            gc.collect()
        (H/f'retime151-{i}.json').write_text(json.dumps(out))
        print(i,[out[k]['steps'] if out[k]['success']else 'fail' for k in ('original','fast','careful')],flush=True)
    os._exit(0)
