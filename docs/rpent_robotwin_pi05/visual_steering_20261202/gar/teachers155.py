"""Offline phase-local variants. Use measured distances on the teacher, never change the policy."""
import os,time,contextlib,json,io,sys,gc
from pathlib import Path
H=Path(__file__).resolve().parent
D=H/'teachers155'
read=lambda f:json.loads(f.read_bytes())
if sys.argv[1] in ('start','check'):
    from concurrent.futures import ThreadPoolExecutor
    import runmaterial147 as host
    D.mkdir(exist_ok=True)
    host.env['PYTHONPATH']=str(H.parent/'eval152')+':'+host.env['PYTHONPATH']
    n=4 if sys.argv[1]=='start' else 1
    with ThreadPoolExecutor(n)as pool:
        assert all(r==0 for r in list(pool.map(lambda i:host.call('teachers155.py',str(i),str(n),sys.argv[1]),range(n))))
    sys.exit()
import numpy as np
from cabinet_preview75 import api
from cabinet_slots import handle_position
from high152 import save,pulse

def replay(sim,seed,cmds):
    ep=sim['restore'](seed);task=ep.task
    bits=sim['touched'](task,[task.object,task.cabinet])
    body=[];obj=[];handles=[]
    for a in cmds:
        task.take_action(a.copy(),action_type='qpos')
        state=ep.env._robot_state(ep.sub)
        body.append(np.r_[state['left_tcp_pose'][:3],state['right_tcp_pose'][:3]])
        obj.append(np.r_[sim['points'](task).ravel(),bits()[0,0]])
        handles.append(handle_position(task))
        if task.eval_success:break
    won=bool(task.eval_success)
    for _ in range(200):task.scene.step()
    return np.asarray(body),np.asarray(obj),np.asarray(handles),won,bool(task.check_success())

def measure(track,cmds,events):
    body,obj,handle,won,stable=track
    r=dict(n=len(obj),success=won,stable=stable)
    for j,goal,col,end in [('item',obj[:,:3],0,6),('handle',handle,3,13)]:
        k=int(np.flatnonzero(cmds[:len(obj),end]<.5)[0])+1
        tcp=body[:k,col:col+3]
        d=np.linalg.norm(tcp-goal[:k],axis=1)
        step=np.linalg.norm(np.diff(tcp,axis=0),axis=1)*1000
        close=d[1:]<=.10
        for key,keep in [('near',close),('air',~close)]:
            v=step[keep]
            r[j+'_'+key]=int(keep.sum())
            r[j+'_'+key+'_v']=round(float(v.mean()),3) if v.size else None
            r[j+'_'+key+'_max']=round(float(v.max()),3) if v.size else None
        r[j+'_close']=round(float(d[-1])*1000,3)
    c,d=events['across']
    k=events['release'][0]-1
    p=obj[k,:3]-obj[k,3:6]
    r.update(z=round(1000*float(obj[c-1:d,2].mean()),2),
      place_z=round(1000*float(obj[events['place'][0]-1,2]),2),
      release_xy=round(1000*float(np.linalg.norm(p[:2])),2),release_z=round(1000*float(p[2]),2))
    return r

def retime(q,e,track,style,level):
    x,o,h,_,_=track
    timepairs=[];events={};last=0
    distance={'approach':np.linalg.norm(x[:,:3]-o[:,:3],axis=1),
              'front':np.linalg.norm(x[:,3:6]-h,axis=1)}
    distance.update(pick=distance['approach'],align=distance['front'])
    for key,(begin,end)in sorted(e.items(),key=lambda b:b[1][0]):
        start=begin-1
        timepairs.extend(range(last,start))
        a,b=start,end;ratio=1.
        if style=='fast':
            if key in ('approach','front'):
                # Stop compressing before the wrist enters the 10 cm contact neighbourhood.
                near=np.flatnonzero(distance[key][a:b]<.115)
                b=max(a,(a+int(near[0])if len(near)else b)-2)
                ratio=(.43,.57,.68,.36)[level]
            if key=='across':
                a+=2;b-=3
                ratio=(.59,.72,.83,.49)[level]
        else:
            if key in ('pick','align'):
                near=np.flatnonzero(distance[key][a:b]<=.098)
                a=(a+int(near[0]))if len(near)else b
                ratio=(2.25,1.65,1.4,2.75)[level]
            if key=='place':
                a+=max(1,(b-a)//3)
                ratio=(1.95,1.65,1.35,2.15)[level]
        pos=len(timepairs)
        n=b-a
        if n>=6 and ratio!=1:
            k=max(5,round(n*ratio));u=np.linspace(0.,1.,k)
            phase=(n-1)*u-(n-k)*min(.8,.85*(n-1)/max(1,abs(n-k)))*np.sin(2*np.pi*u)/(2*np.pi)
            timepairs.extend(range(start,a));timepairs.extend(a+np.clip(phase,0,n-1));timepairs.extend(range(b,end))
        else:timepairs.extend(range(start,end))
        events[key]=[pos+1,len(timepairs)]
        last=end
    timepairs=np.r_[timepairs,np.arange(last,len(q))]
    assert min(np.diff(timepairs))>0
    v=np.stack([np.interp(timepairs,np.arange(len(q)),col)for col in q.T],1)
    for key in ('pull','close','grab','lift','release')+(('pick','align','place')if style=='fast' else ('approach','front','across')):
        assert np.array_equal(v[events[key][0]-1:events[key][1]],q[e[key][0]-1:e[key][1]])
    return v,events,timepairs

def lift(q,e,old,level):
    a,b=e['across']
    wt=1-pulse(np.clip((np.arange(1,len(q)+1)-a+2)/(b-a+1),0,1))
    v=q.copy()
    v[:,:6]+=((old[:,:6]-q[:,:6])*wt[:,None])*(1.,.80,.62)[level]
    assert np.array_equal(v[b-1:],q[b-1:]) and np.array_equal(v[:e['lift'][0]-1],q[:e['lift'][0]-1])
    assert np.array_equal(v[:,6:],q[:,6:])
    return v,e,np.arange(len(q))

def make(sim,seed,paths):
    def load(path):
        with np.load(path)as z:return z['commands'],json.loads(str(z['events']))
    raw=H/f'variants152/{seed}-normal.npz'
    q,e=load(raw)
    data={}
    track=replay(sim,seed,q)
    data['normal']=measure(track,q,e)
    assert data['normal']['success']
    for name in ('fast','careful','lift_high'):
        old,prev=load(H/paths[name]['path'])
        data['old_'+name]=measure(replay(sim,seed,old),old,prev)
        assert data['old_'+name]['success'] and data['old_'+name]['stable']
        for k in range(3):
            tag=name+str(k)
            file=D/f'{seed}-{tag}.npz'
            if k and data[name+'0']['success']and data[name+'0']['stable'] and k>1:break
            v,ev,clock=lift(q,e,old,k)if name=='lift_high'else retime(q,e,track,name,k)
            state=replay(sim,seed,v)
            rec=measure(state,v,ev)
            data[tag]=rec
            if rec['success'] and rec['stable']:
                save(D,seed,tag,rec,v,ev,clock,*state[:2])
                if k>0:break
    return data
if __name__=='__main__':
    rows=read(H/'frames152/manifest.json')
    bank={}
    for r in rows:
        if r['style']!='recovery':bank.setdefault(r['seed'],{})[r['style']]=r
    assert len(bank)==34
    sim=api()
    for seed in sorted(bank)[int(sys.argv[2])::int(sys.argv[3])]:
        f=D/f'{seed}.json'
        if not f.exists():
            with contextlib.redirect_stdout(io.StringIO()):
                data=make(sim,seed,bank[seed])
            f.write_text(json.dumps(data))
            print(seed,{k:(v['n'] if v['success'] and v['stable'] else 'miss') for k,v in data.items()},flush=True)
            gc.collect()
        if sys.argv[4]=='check':break
    os._exit(0)
