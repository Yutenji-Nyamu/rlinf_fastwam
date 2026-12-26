"""Counterfactual order teacher from archived absolute joint commands. CPU replay only."""
from pathlib import Path
import os,json,sys,subprocess,traceback
import numpy as np
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
M=D.parent
T=M.parent/'train174-32-12'
def read(f):return json.loads(f.read_bytes())
def save(f,d):
    tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False));tmp.replace(f)
def cases():
    rows=read(T/'mix143.json')['all']
    for r in sorted((r for r in read(M/'frames152/manifest.json')if r['style']=='lift_high'),key=lambda x:x['seed']):
        i=r['episode']
        assert rows[i]['episode']==i and rows[i]['pool']=='raw'
        with np.load(M/'retimeinput151.npz')as z:q=z[str(i)].astype(float)
        yield r['seed'],i,rows[i]['events'],q,r['text']
def retime(e,q,order):
    if '_W' in order:
        base,amount=order.split('_W')
        act,labels=retime(e,q,base)
        # Slightly rotate the wrist from approach through the end of the lift.
        time=np.arange(1,len(act)+1)
        knots=[labels['approach'][0],labels['approach'][1],labels['lift'][1],labels['across'][1]]
        act[:,5]+=np.interp(time,knots,[0,1,1,0])*np.deg2rad(int(amount))
        return act,labels
    if '_' in order:
        name,extra=order.split('_')
        act,labels=retime(e,q,name)
        # Retry a slip by slowing transport without changing the target or grasp.
        extra=int(extra)
        lo,hi=labels['across']; n=hi-lo+1
        x=np.linspace(0,n,n+extra+1)[1:]
        y=np.stack([np.interp(x,np.arange(n+1),col)for col in act[lo-2:hi].T],axis=1)
        for k,(u,v)in labels.items():labels[k]=[u+extra*(u>hi),v+extra*(v>=hi)]
        return np.concatenate([act[:lo-1],y,act[hi:]]),labels
    if order=='TOGETHER':
        a=e['lift'][0]-1
        b=e['across'][0]-1
        start=e['pull'][0]-1
        x=q.copy()
        x[start:start+(b-a),:7]=q[a:b,:7]
        x[start+(b-a):b,:7]=q[b-1,:7]
        lab={**e,'lift':[k+start-a for k in e['lift']]}
        return x,lab
    a=e['front'][0]-1;b=e['lift'][0]-1;c=e['across'][0]-1
    assert e['close'][1]<a and e['pull'][1]<b and e['lift'][1]<c
    # Cut only at rest. Replay the other arm's resting state in the active phase.
    split={'G':(0,a),'O':(a,b),'L':(b,c),'P':(c,len(q))}
    left,right=[],[]
    for phase in order:
        s,t=split[phase]
        if phase=='O':
            right.extend(range(s,t));left.extend([left[-1] if left else 0]*(t-s))
        else:
            left.extend(range(s,t));right.extend([right[-1] if right else 0]*(t-s))
    baseline=order=='GOLP'
    target=q.copy() if baseline else np.c_[q[left,:7],q[right,7:]]
    labels={}
    for key,(u,v)in e.items():
        phase=next(k for k,(s,t)in split.items() if s<v<=t)
        off=sum(split[x][1]-split[x][0]for x in order[:order.index(phase)])-split[phase][0]
        labels[key]=[u+off,v+off]
    return target,labels
def replay(r,order):
    from cabinet_preview75 import api
    sim=api()
    seed,i,e,q,prompt=r
    commands,events=retime(e,q,order)
    env=sim['restore'](seed);task=env.task
    st=lambda:env.env._robot_state(env.sub)
    states=[st()['qpos_target14'].copy()]; trace=[sim['points'](task).copy()]
    for j,act in enumerate(commands):
        task.take_action(act.copy(),action_type='qpos')
        states.append(st()['qpos_target14'].copy())
        trace.append(sim['points'](task).copy())
        if task.eval_success:break
    n=j+1
    success=bool(task.eval_success)
    for _ in range(200):task.scene.step()
    stable=bool(task.check_success())
    tr=np.array(trace);states=np.array(states,dtype='f')
    first=lambda cond:int(np.argmax(cond))if np.any(cond)else None
    opening=tr[0,1,1]-tr[:,1,1];height=tr[:,0,2]-tr[0,0,2]
    grip=first(states[:,6]<.2);pull=first(opening>.03);lift=first(height>.05)
    record=dict(seed=seed,episode=i,order=order,n=n,success=success,stable=stable,
         grip=grip,pull=pull,lift=lift,aperture_mm=round(float(opening.max())*1000,1),
         rise_mm=round(float(height.max())*1000,1))
    key=f'{seed}-{order}';out=D/'cpu'
    np.savez_compressed(out/(key+'.npz'),q=states,commands=commands[:n],physical=tr,events=json.dumps(events),text=prompt)
    save(out/(key+'.json'),record)
def run(count,workers,variants):
    os.nice(12)
    sys.path.insert(0,str(M));import runmaterial147 as host
    assert not host.env['CUDA_VISIBLE_DEVICES'] and host.env['VK_DRIVER_FILES']=='/dev/null'
    out=D/'cpu';out.mkdir(exist_ok=True)
    if count==0:
        jobs=[(int(v.split('-')[0]),v.split('-')[1])for v in variants]
    else:
        jobs=[(seed,o)for seed,*_ in list(cases())[:count] for o in (variants or ('GOLP','OGLP','GLOP'))]
    def execute(x):
        seed,order=x;k=f'{seed}-{order}'
        if (out/(k+'.json')).exists():return 0
        with (out/(k+'.log')).open('w') as f:
            return subprocess.call([host.AP,'-Bu',__file__,'one',str(seed),order],env=host.env,cwd=host.B/'rpent',stdout=f,stderr=f,timeout=270)
    with ThreadPoolExecutor(workers)as pool:rc=list(pool.map(execute,jobs))
    print('trials',len(rc),'errors',sum(x!=0 for x in rc))
if __name__=='__main__':
    if sys.argv[1]=='one':
        try:replay(next(x for x in cases()if x[0]==int(sys.argv[2])),sys.argv[3]);os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3:])
