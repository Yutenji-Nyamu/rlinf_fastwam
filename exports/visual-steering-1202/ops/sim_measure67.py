"""Time resident simulation work independently of cold start. Use only in the isolated copy."""
import os,json,time,threading,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
origin=time.monotonic
def save(p,row):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(row))
    tmp.replace(p)
def usage():
    t=Path('/proc/thread-self/schedstat').read_text().split()
    return np.array([origin(),time.thread_time(),int(t[1])*1.e-9,int(t[2]),time.process_time()])
def timings(w):
    return dict(zip(['elapsed','thread_cpu','runqueue','slices','process_cpu'],map(float,usage()-w)))
def digest(obj):
    return hashlib.sha256(np.ascontiguousarray(obj).tobytes()).hexdigest()
local=threading.local()
def observe(call,*args,**kw):
    t=usage()
    local.gate=0.
    out=call(*args,**kw)
    a=timings(t)
    a['lock']=local.gate
    if hasattr(local,'obs'):local.obs.append(a)
    return out

def probe(ep,route,folder,actions,counters,timers):
    # The scored 50 actions are already stored. Further pulses time this resident worker.
    idx=ep.trial_lane
    root=folder.parents[1]
    proc=int(folder.parent.name)
    if route=='TE':
        w=usage()
        ep.observe()
        save(folder/f'te-read-{idx}.json',timings(w))
        return
    rounds=[]
    for rep,width in enumerate([12,16,16,12]):
        prefix=f'b{rep}-'
        flag=root/(prefix+'go')
        stop=origin()+940
        (root/(prefix+str(proc)+'-'+str(idx)+'.ready')).touch()
        while not flag.exists():
            if (root/'abort').exists() or origin()>stop:raise TimeoutError('barrier')
            time.sleep(.04)
        if proc>=width:continue
        before=timers.copy()
        counts=counters.copy()
        local.obs=[]
        wall=time.time()
        pre=usage()
        out=ep.sub.step(actions)
        result=timings(pre)
        result.update(start=wall,stop=time.time(),rank=proc,lane=idx,round=rep,procs=width,
                      sub=dict(timers-before),counts=dict(counters-counts),camera=local.obs[:],
                      score=digest(np.array(out['reward'])),robot=digest(ep.task.robot.left_entity.get_qpos()),
                      rgb={k:digest(v) for k,v in out['obs'].items()if isinstance(v,np.ndarray)and v.ndim>=3})
        rounds.append(result)
        save(folder/f'loop-{idx}.json',rounds)
        (root/(prefix+str(proc)+'-'+str(idx)+'.done')).touch()
    return

def control(root):
    stop=origin()+1460
    try:
        for rep,width in enumerate([12,16,16,12]):
            prefix=f'b{rep}-'
            if rep==0:
                while not (root/"actor_ready").exists():
                    if (root/"abort").exists() or origin()>stop:raise TimeoutError("actor")
                    time.sleep(.2)
            for suff,need in [('ready',128),('done',8*width)]:
                while len(list(root.glob(prefix+'*.'+suff)))<need:
                    if (root/'abort').exists() or origin()>stop:raise TimeoutError(prefix+suff)
                    time.sleep(.1)
                if suff=='ready':
                    print(time.ctime(),'resident',rep,width,flush=True)
                    (root/(prefix+'go')).touch()
            (root/(prefix+'end')).touch()
    except BaseException:
        (root/'abort').touch()
        raise

def twpatch(src):
    # Insert counters after the existing baseline. Never edit the original deployment.
    t=src/'sim_trial_twin.py'
    s=t.read_text()
    old='        return dict(seed=ep.seed, member=ep.trial_lane, steps=ep.task.take_action_cnt,'
    assert s.count(old)==1
    s=s.replace(old,old.replace('return dict','record=dict'))
    old='    sensor.Episode = instance'
    s=s.replace(old,'        from sim_measure67 import probe\n        probe(ep,route,folder,actions,counts,timers)\n        return record\n\n'+old)
    # Record the complete camera path, including the single display lock.
    h=src/'sim_bench61.py'
    z=h.read_text()
    assert z.count('task.get_obs=get')==1
    z=z.replace('task.get_obs=get','from sim_measure67 import observe as timed_get\n            task.get_obs=lambda *a,**kw:timed_get(get,*a,**kw)')
    assert z.count('with gate:')==1
    z=z.replace('with gate:', 'from sim_measure67 import local\\n                    stamp=time.monotonic()\\n                    with gate:\\n                        local.gate=time.monotonic()-stamp'.replace('\\n','\n'))
    for p,d in [(h,z),(t,s)]:
        compile(d,str(p),'exec')
        p.write_text(d)
