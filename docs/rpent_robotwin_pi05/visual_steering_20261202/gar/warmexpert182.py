"""Scan-object only. Reuse native Robot.reset after replaying known successful and failed scenes per lane."""
import os,time,gc,traceback
from pathlib import Path

class Lane:
    def __init__(self,check,folder,training,cls,cfg,sha,read,save,digest):
        self.check=check;self.folder=folder;self.cls=cls;self.cfg=cfg;self.training=training
        self.sha=sha;self.read=read;self.save=save;self.digest=digest
        self.keep=None;self.enabled=None
        self.dest=Path(__file__).resolve().parent/'warm-screen'
        self.dest.mkdir(exist_ok=True)
    def task(self):
        new=self.cls()
        if self.keep is not None:
            new.robot=self.keep
            for arm in (new.robot.left_planner,new.robot.right_planner):
                arm.motion_gen.reset(reset_seed=True)
                arm.motion_gen_batch.reset(reset_seed=True)
        close=new.close_env
        def release(*a,**kw):
            self.keep=getattr(new,'robot',None)
            try:return close(*a,**kw)
            finally:del new.close_env
        new.close_env=release
        return new
    def handle(self,seed,cls):
        return self.check(self.folder.name,self.training,seed,cls,self.cfg,self.sha)
    def test(self):
        trials=[]
        for status in ('passed','expert_failed'):
            pool=[r for r in sorted((self.folder/'screen').glob('*.json'),key=lambda p:int(p.stem))if self.read(r)['status']==status][:48]
            prev=self.read(pool[os.getpid()%len(pool)])
            now=self.handle(prev['seed'],self.task)
            fields=['status','seed','expert','training_episode','text','episode_info','layout','vector_sha256']
            mismatch=[k for k in fields if self.digest(now.get(k))!=self.digest(prev.get(k))]
            trials.append(dict(seed=prev['seed'],previous=prev['seconds'],elapsed=now['seconds'],flag=status,mismatch=mismatch))
            if mismatch or not self.keep:break
        self.enabled=(len(trials)==2 and self.keep is not None and not any(r['mismatch']for r in trials)
                    and sum(r['elapsed']for r in trials)<sum(r['previous']for r in trials))
        self.save(self.dest/(str(os.getpid())+'.json'),dict(accepted=self.enabled,probes=trials))
        if not self.enabled:self.keep=None;gc.collect()
    def evaluate(self,seed):
        if self.enabled is False:return self.handle(seed,self.cls)
        try:
            if self.enabled is None and self.keep is not None:self.test()
            if self.enabled is False:return self.handle(seed,self.cls)
            warmed=bool(self.enabled and self.keep is not None)
            row=self.handle(seed,self.task)
            row['reset_planner']=warmed
            return row
        except Exception:
            self.enabled=False;self.keep=None
            self.save(self.dest/(str(os.getpid())+'-fail.json'),dict(reason=traceback.format_exc()[-512:]))
            gc.collect()
            return self.handle(seed,self.cls)

def install(source):
    point='    for s in todo:'
    assert source.count(point)==1
    before='        row=check(name,training,s,cls,cfg,sha)'
    assert source.count(before)==1
    return source.replace(point,'''    helper=None
    if name=='scan_object':
        from warmexpert182 import Lane
        helper=Lane(check,folder,training,cls,cfg,sha,read,save,digest)
    for s in todo:''').replace(before,'''        row=helper.evaluate(s) if helper else check(name,training,s,cls,cfg,sha)''')
