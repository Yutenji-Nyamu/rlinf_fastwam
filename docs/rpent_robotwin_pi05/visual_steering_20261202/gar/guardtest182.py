"""Isolated no-GPU test with the same retry entry used by the foreground queue."""
import os,sys,json,tempfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as NS
from contextlib import ExitStack
from pipeline182 import call
import guard182 as g

def exercise():
    with tempfile.TemporaryDirectory()as name,ExitStack()as ctx:
        root=Path(name);a=root/'five';a.mkdir();(a/'learn_joint.log').touch()
        pause=root/'multi181'/'pause';pause.parent.mkdir();pause.touch()
        home=root/'handoff182'/'joint';home.mkdir(parents=True)
        g.write(home/'draws32.json',dict(edges=[0,6500,13500,200000]))
        for part,size in enumerate([850,885,880]):
            f=home/'active'/f'32-{part}'
            f.mkdir(parents=True)
            g.write(f/'map.json',dict(gib=size))
        q=root/'queue.json';order=['5-task 200000 train','5-task eval','drawer','fallback']
        g.write(a/'priority.json',dict(schedule=order))
        def owner(pid=31,stage='train',mode='joint'):
            g.write(q,dict(stage='gar182_'+stage,pid=pid,cards=[5,6],order=order,mode=mode))
        for k,v in dict(A=a,M=root,Q=q,W=home.parent,JOBS=root).items():ctx.enter_context(patch.object(g,k,v))
        ctx.enter_context(patch.object(g.space182,'room',lambda *args:False))
        owner()
        assert g.responsible('joint',31) and not g.responsible('single',31)
        assert not g.responsible('joint',71)
        owner(stage='score_joint');assert not g.responsible('joint',31);owner()
        x=NS(at=6500,ram=965,disk=148,busy=False)
        def idle():
            if x.busy:raise RuntimeError('occupied')
        for k,v in dict(available=lambda:x.ram,idle=idle).items():ctx.enter_context(patch.object(g,k,v))
        ctx.enter_context(patch.object(g.shutil,'disk_usage',lambda _:NS(free=x.disk*2**30)))
        assert g.free('joint',6000)and not g.free('joint',6500)
        x.ram=1200;x.disk=22;assert not g.free('joint',6500)
        x.disk=148;x.busy=True;assert not g.free('joint',6500);x.busy=False
        assert g.free('joint',6500)
        delays=[];starts=[]
        ctx.enter_context(patch.object(g.time,'sleep',lambda delay:delays.append(delay)))
        ctx.enter_context(patch.object(g,'confirmed',lambda job,mode:x.at))
        def launch():
            owner()
            starts.append(x.at)
            if len(starts)==5:x.at+=500
            return 31,(-9 if len(starts)<9 else 0)
        assert g.run('joint',launch)==0 and starts==[6500]*5+[7000]*4
        assert delays==[30,60,120,240,30,60,120,240]
        assert g.run('joint',lambda:(31,1))==1
        for cause in ('OutOfMemoryError','OOM-kill','No space left on device','WorkerCrashedError',
                      'GAR driver exit 137','GAR driver exit -9'):
            assert g.transient(1,cause)
        for name in ('hold.train','hold.pipeline'):
            flag=a/name;flag.touch()
            try:g.run('joint',lambda:(31,137))
            except InterruptedError:pass
            else:raise AssertionError(name)
            flag.unlink()
        owner(stage='score_joint')
        try:g.run('joint',lambda:(31,-9))
        except InterruptedError:pass
        else:raise AssertionError('handoff')
        print('PASS',starts,delays)

def integration():
    import pipeline182 as p
    with tempfile.TemporaryDirectory()as tmp,ExitStack()as s:
        root=Path(tmp);a=root/'work';a.mkdir()
        d=root/'multi181';d.mkdir();(d/'pause').touch()
        q=root/'q.json';order=['joint','score','single','fallback']
        p.write(a/'priority.json',dict(schedule=order))
        p.write(q,dict(stage='gar182_pool_joint',cards=[5,6],order=order,pid=os.getpid()))
        for module in (g,p):
            s.enter_context(patch.object(module,'A',a))
            s.enter_context(patch.object(module,'Q',q))
        s.enter_context(patch.object(g,'M',root))
        for module,key,value in [(g,'confirmed',lambda *args:7000),(g,'free',lambda *args:True),
                                  (p,'idle',lambda:None),(g.time,'sleep',lambda n:None)]:
            s.enter_context(patch.object(module,key,value))
        seen=[]
        def create(cmd,**kwargs):
            assert cmd[-1]=='joint'and cmd[-2].endswith('train182.py')
            seen.append(cmd[-1])
            pid=5000+len(seen)
            assert p.read(q)['stage']=='gar182_learn_joint' and p.read(q)['pid']==os.getpid()
            if len(seen)==1:
                p.write(q,dict(stage='gar182_failure',mode='joint',pid=pid,order=order,cards=[5,6]))
                kwargs['stdout'].write(b'CUDA out of memory\n');kwargs['stdout'].flush()
            return NS(pid=pid,wait=lambda:[1,-9,0][len(seen)-1])
        s.enter_context(patch.object(p.subprocess,'Popen',create))
        p.call('learn_joint','train182.py','joint')
        assert seen==['joint']*3 and p.read(a/'retry-joint.json')['retry']==2
        print('PASS integration',seen)

if __name__=='__main__':
    exercise()
    integration()
