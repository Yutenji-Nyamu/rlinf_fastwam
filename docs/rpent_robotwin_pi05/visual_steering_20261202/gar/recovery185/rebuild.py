"""185. Preserve each failed GAR 180k prefix. Train only after intervention."""
from pathlib import Path
from collections import Counter
import numpy as np
import sys, os, contextlib, hashlib, traceback, time, json
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parent/'five182')]
from world182 import A,M,D,tasks,make,init,close,state,world,write,read
from variant182 import Arm,lift,ramp
from select182 import events
from recovery182 import initial,converge,align,bridge
G=M.parent
OUT=G/'handoff182/recovery185'
S=G/'handoff182/joint/scores'
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def folder(t,s,k=180000,ch=5):return S/str(k)/str(t)/str(ch)/str(s)
def bank(t):return read(D/'tasks'/tasks[t]/'bank.json')
def tape(t,s,k=180000,ch=5):
    p=folder(t,s,k,ch); meta=read(p/'result.json')
    assert meta['seed']==s and meta['task']==tasks[t] and not meta['errors']
    with np.load(p/'tape.npz')as ref:
        act,st,w=(ref[v]for v in ('commands','states','world'))
    assert act.shape==(meta['steps'],14) and len(st)==len(w)==len(act)+1
    for key,arr in zip(('commands','states','world'),(act,st,w)):assert meta['hashes'][key]==digest(arr)
    return act,st[:,:14],np.concatenate([w,st[:,None,26:29],st[:,None,33:36]],axis=1)
def label(t,w,q):
    delta=w[:,:2,2]-w[0,:2,2]
    up=delta.max(0)
    if t in (0,1,2) and up[0]<.033:return 'no_lift'
    if t==1:
        if w[:,0,0].max()<0:return 'handover_before_center'
        return 'handover_or_place'
    if t==2:
        near=(np.abs(w[:,0]-w[:,1]).sum(1)<.15)&(delta[:,0]>.0)
        if not near.any():return 'can_not_near_basket'
        return 'basket_not_lifted' if up[1]<.033 else 'basket_lift_or_stability'
    if t==4:
        if up[0]<.033:return 'scanner_not_lifted'
        return 'object_not_lifted' if up[1]<.033 else 'scan_alignment_or_hold'
    if t==0:return 'drawer_or_place'
    return 'box'
def analyse():
    rows=[];summary=[]
    for t in range(5):
        b=bank(t)
        assert len(set(b['seeds']))==192
        sub=[]
        for s in b['seeds']:
            p=folder(t,s);meta=read(p/'result.json')
            assert meta['scenes']==b['sha256'] and meta['text']==b['by_seed'][str(s)]['text'] and meta['errors']==0
            if meta['success']:continue
            a,q,w=tape(t,s)
            reactions=[json.loads(x) for x in (p/'reaction.jsonl').read_text().splitlines() if x]
            good=[]
            for step,ch in [(177500,5),(200000,5),(177500,7),(177500,8),(177500,6)]:
                r=read(folder(t,s,step,ch)/'result.json')
                if r['success'] and r['scenes']==meta['scenes']and r['text']==meta['text']:good.append([step,ch])
            moves=[np.flatnonzero(q[:,k]<.5) for k in [6,13]]
            row=dict(key=f'repair185-{t}-{s}',t=t,seed=s,mode=label(t,w,q),
                closes=[int(r[0]) if len(r) else None for r in moves],
                lifts_mm=np.round((w[:,:2,2]-w[0,:2,2]).max(0)*1000,1).astype(float).round(1).tolist(),
                trigger=sum(int(bool(r.get('accepted') or r.get('executed_goals'))) for r in reactions),
                alternatives=good,train_scene=s in b['training_scene_overlap'])
            rows.append(row);sub.append(row)
        summary.append(dict(task=tasks[t],n=192,failure=len(sub),alternate=sum(bool(r['alternatives'])for r in sub),
                         modes=Counter(r['mode']for r in sub)))
    write(OUT/'fail.json',dict(weight=180000,channel=5,tasks=summary,rows=rows))
    print(summary)
def measure(ep):
    if ep.t:return world(ep)
    st=state(ep)
    return np.array(st['qpos_target14'],dtype='f'),np.stack([ep.task.object.get_pose().p,ep.task.cabinet.get_functional_point(0)[:3],st['left_tcp_pose'][:3],st['right_tcp_pose'][:3]]).astype('f')
def replay(t,s,row,a,cut,prior,scan=False):
    ep=make(t,s,row['episode_info'])
    try:
        task=ep.task
        assert task.get_info()==row['episode_info']
        ep.env.set_task_language(row['text'])
        q,w=measure(ep); Q,W=[q],[w];axis=[]
        for u in a[:task.step_lim]:
            if scan:axis.append(task.scanner.get_functional_point(0))
            task.take_action(np.array(u,float),action_type='qpos')
            q,w=measure(ep);Q.append(q);W.append(w)
            if task.eval_success:break
        n=len(Q)-1
        passed=bool(task.eval_success)
        Q,W=np.array(Q),np.array(W)
        drift=float(abs(W[:cut+1]-prior[:cut+1]).max()) if n>=cut else float('inf')
        settled=False
        if passed:
            for _ in range(200):task.scene.step()
            settled=bool(task.check_success())
        return dict(n=n,ok=passed,stable=settled,error=drift),dict(act=a[:n],w=W,q=Q,after=measure(ep)[1]),np.array(axis)
    finally:close(ep)
def prefix(row):
    t=row['t'];s=row['seed'];b=bank(t)['by_seed'][str(s)]
    a,q,w=tape(t,s)
    loc=OUT/'candidate';loc.mkdir(exist_ok=True)
    key=row['key'];path=loc/(key+'.json')
    if path.exists():return
    ep=make(t,s,b['episode_info'])
    try:arms=[Arm(ep.task.robot,v)for v in ['left','right']]
    finally:close(ep)
    def attempts():
        for k,ch in row['alternatives'][:2]:
            ref,qr,wr=tape(t,s,k,ch)
            m=min(len(ref),len(a))
            cutpoints=[x for x in row['closes'] if x]
            close_step=min(cutpoints or [54])
            # Interpolate the transition before contact. Exact failed prefix, then
            # the measured successful continuation at the same pose and timing.
            anchor=min(m-18,close_step-19)
            if row['mode'] in ('scan_alignment_or_hold','handover_or_place','basket_not_lifted','drawer_or_place'):
                anchor=min(m-25,int(np.argmax((w[:m,0,2]-w[0,0,2])>.045))+15)
            for cut in (anchor,max(6,min(close_step-28,30))):
                if cut<4:continue
                r=min(18,m-cut)
                mix=ramp(np.arange(1,r+1)/r)
                z=ref.astype(float).copy()
                z[:cut]=a[:cut]
                z[cut:cut+r]=a[cut:cut+r]*(1-mix[:,None])+z[cut:cut+r]*mix[:,None]
                yield 'phase_bridge',[k,ch],cut,z
        if t in [1,2]:
            for fn in (initial,converge):
                for trial in fn(t,b,a,q,w,[],arms):
                    yield trial
                    break
        if t==4 and row['mode']=='scan_alignment_or_hold':
            _,_,extra=replay(t,s,b,a,0,w,True)
            yield from align(t,b,a,q,w,extra,arms)
    log=[]
    for mode,param,cut,cmd in attempts():
        cut=int(cut)
        assert cut>0 and np.array_equal(cmd[:cut],a[:cut])
        r,tr,_=replay(t,s,b,cmd,cut,w)
        log.append(dict(mode=mode,param=param,cut=cut,**r))
        print('trial',key,log[-1],file=sys.__stdout__,flush=True)
        if r['error']>1e-5:break
        if not r['ok'] or not r['stable'] or r['n']<=cut:continue
        n=r['n']
        data=dict(key=key,t=t,seed=s,episode=s,task=tasks[t],style='recovery',mode=mode,cut=cut,n=n,
                  stop=n,events=events(tr['q'],t),control=digest(tr['act']),text=b['text'],params=b['episode_info'],
                  valid=True,success=True,stable=True,info_ok=True,trigger=row['mode'],ref=param)
        tmp=loc/(key+'.tmp.npz')
        np.savez_compressed(tmp,**tr);tmp.replace(loc/(key+'.npz'))
        write(path,dict(tries=log,row=data))
        return
    write(path,dict(tries=log,row=None))
def worker(k,n):
    os.nice(10)
    from sim_cpu79 import prepare_physics
    prepare_physics();init()
    rows=read(OUT/'fail.json')['rows']
    order=[1,2,4,0,3]
    for i in range(max(Counter(r['t']for r in rows).values())):
        for t in order:
            group=sorted([r for r in rows if r['t']==t],key=lambda r:not r['alternatives'])
            if i>=len(group) or (i*len(order)+order.index(t))%n!=k:continue
            if (OUT/'hold').exists():return
            row=group[i]
            try:
                with open(os.devnull,'w') as f,contextlib.redirect_stdout(f):prefix(row)
                print('done',row['key'],flush=True)
            except Exception:traceback.print_exc()
if __name__=='__main__':
    if len(sys.argv)==1:analyse()
    else:
        try:worker(*map(int,sys.argv[1:3]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
