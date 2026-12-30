"""Record only executed RT2 EE solver replies after binding ScenePlans. No model inputs.

Each key is compatible with xremedy186_pack.replay. 1-based task.take_action_cnt.
A new filename writes a new segment; repeating that filename extends its own segment.
"""
from pathlib import Path
from functools import wraps
import hashlib,os,re
import numpy as np

def _root(side,i):
    return side[0]+str(i)+'_'

def check(data):
    ids=sorted({int(m[1])for k in data if (m:=re.fullmatch('[lr]([0-9]+)_request',k))})
    if ids and (ids[0]<1 or ids!=list(range(ids[0],ids[-1]+1))):raise ValueError('missing EE action')
    failed=points=0;fields=set()
    for i in ids:
        for side in ('left','right'):
            k=_root(side,i)
            fields.update((k+'request',k+'status'))
            if not np.isfinite(data[k+'request']).all():raise ValueError(k+'request')
            if data[k+'status'].item()=='Success':
                fields.update((k+'position',k+'velocity'))
                p,v=data[k+'position'],data[k+'velocity']
                if p.shape!=v.shape or len(p)<1 or not np.isfinite(p).all() or not np.isfinite(v).all():raise ValueError(k)
                points+=len(p)
            else:failed+=1
    if fields!=set(data):raise ValueError('unexpected trajectory fields')
    return dict(first=ids[0] if ids else None,last=ids[-1] if ids else None,commands=len(ids),
                calls=2*len(ids),failed=failed,arm_samples=points)

def load(*files):
    data={}
    for path in files:
        with np.load(path,allow_pickle=False)as z:
            chosen=dict(z)
            if set(data)&set(chosen):raise ValueError('overlapping EE plans')
            check(chosen)
            data.update(chosen)
    check(data)
    return data

class Recorder:
    def __init__(self,task):
        self.task=task
        self.data={}
        self.next=int(task.take_action_cnt)+1
        self.segments={}
        for side in ('left','right'):self._bind(side)
    def _bind(self,side):
        robot=self.task.robot
        attr=side+'_plan_path'
        original=getattr(robot,attr)
        @wraps(original)
        def measured(target,*args,**kwargs):
            key=_root(side,int(self.task.take_action_cnt))
            request=np.asarray(target).copy()
            reply=original(target,*args,**kwargs)
            if key+'request'in self.data:raise ValueError('duplicate EE command '+key)
            status=str(reply['status'])
            self.data[key+'request']=request
            self.data[key+'status']=np.asarray(status)
            if status=='Success':
                for k in ('position','velocity'):self.data[key+k]=np.asarray(reply[k]).copy()
            return reply
        setattr(robot,attr,measured)
    def save(self,dest):
        path=Path(dest).resolve()
        first=self.segments.get(path,self.next)
        end=int(self.task.take_action_cnt)
        payload={k:v for k,v in self.data.items()if first<=int(k[1:k.index('_')])<=end}
        receipt=check(payload)
        if receipt['commands']!=end-first+1:raise ValueError('missing solver requests')
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.tmp-'+str(os.getpid()))
        with tmp.open('wb')as f:np.savez(f,**payload)
        receipt.update(bytes=tmp.stat().st_size,sha256=hashlib.sha256(tmp.read_bytes()).hexdigest())
        tmp.replace(path)
        self.segments[path]=first
        self.next=end+1
        return receipt

def bind(task):
    recorder=getattr(task,'_save_ee187',None)
    if recorder is None:
        recorder=Recorder(task)
        task._save_ee187=recorder
    return recorder
