"""Dry-run the watchdog with failed jobs, a busy GPU, RAM pressure, an advancing checkpoint and evaluation handover."""
from types import SimpleNamespace
from unittest.mock import patch
import guard176 as guard
import json
def run():
    q=dict(pid=101,stage='gar174_train',window=100,cards=[5,6],task='put_object_cabinet')
    job=SimpleNamespace(dead=True,latest=33000,launches=[],pending=0,free=820,busy=True,tick=0,events=[])
    def fake_read(p):
        return dict(q) if p==guard.Q else {'latest':job.latest}
    def log(action,**kw):
        job.events.append(dict(action=action,**kw))
    def sleep(n):
        job.tick+=n
        if job.tick>1500:raise AssertionError('wrong handoff')
        if n==45:job.free=1035
        if n==15:
            if len(job.launches)<=2:job.dead=True
            elif len(job.launches)==3:job.latest=33500
            else:job.latest=34000
        if n==20:
            if job.latest==33500:job.dead=True
            if job.latest==34000:q['stage']='gar174_eval'
    def idle():
        if job.busy:
            job.busy=False
            raise RuntimeError('busy')
    def launch(name):
        assert job.dead and name=='run174' and job.free>=919 and not job.busy
        job.dead=False
        job.launches.append(job.latest)
        q['pid']+=1
        return SimpleNamespace(pid=q['pid'],poll=lambda:1 if job.dead else None)
    with patch.multiple(guard,read=fake_read,checkpoint=lambda:job.latest,report=log,live=lambda *a:not job.dead,
         poll=lambda:[],needs=lambda k:919,available=lambda:job.free,idle=idle,launch=launch,
         released=lambda *a:job.dead,restore_extra=lambda:None,time=SimpleNamespace(sleep=sleep)):
        guard.watch()
    assert job.launches==[33000,33000,33000,33500]
    assert [e['delay']for e in job.events if e['action']=='backoff']==[30,60,120,30]
    assert [e['step']for e in job.events if e['action']=='resumed']==[33500,34000]
    assert job.events[-1]['action']=='handoff'
    print(json.dumps(job.events))
if __name__=='__main__':run()
