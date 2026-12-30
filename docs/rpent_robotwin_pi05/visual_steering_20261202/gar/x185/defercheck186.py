"""CPU contract test using the installed initializer, the production lazy wrapper and a spy, plus timing from real logs.
No import or modification of the running jobs. This test cannot measure GPU latency or physical fidelity."""
import ast
from collections import Counter
import hashlib
import json
import runpy
from pathlib import Path
from statistics import median
from types import SimpleNamespace as NS
from defer186 import install

def contract(source, lazy):
    tree=ast.parse(source.read_text())
    cls=next(c for c in ast.walk(tree) if isinstance(c,ast.ClassDef) and c.name=='CuroboPlanner')
    cls.body=[m for m in cls.body if getattr(m,'name','')=='__init__']
    assert len(cls.body)==1 and not cls.bases and not cls.decorator_list
    lazy_class=runpy.run_path(str(lazy))['lazy_planner_class']
    out={}
    for variant in ('plain','defer'):
        events=[]
        class Probe:
            def __init__(self,cfg):self.kind=cfg
            def warmup(self,**kw):events.append((self.kind,'warmup',kw))
            def reset(self,**kw):events.append((self.kind,'reset',kw))
            def plan_single(self):events.append((self.kind,'plan_single'))
            def plan_batch(self):events.append((self.kind,'plan_batch'))
        def cfg(*a,**kw):return 'batch' if 'num_graph_seeds' in kw else 'single'
        d=NS(ta=NS(setup_logging=lambda *x:None),logger=NS(setup_logger=lambda **x:None),
            MotionGenConfig=NS(load_from_robot_config=cfg),MotionGen=Probe,CONFIGS=NS(ROTATE_NUM=8))
        if variant=='defer':stats=install(d)
        exec(compile(ast.Module(body=[cls],type_ignores=[]),str(source),'exec'),vars(d))
        klass=lazy_class(d.CuroboPlanner)
        arms=[klass(NS(p=[0,0,0]),[],[],dict(planner={'frame_bias':0})) for _ in range(2)]
        assert not events
        for t in range(160):
            for obj in arms:
                obj.motion_gen.reset(reset_seed=True)
                obj.motion_gen.plan_single()
        out[variant]=dict(single_warmups=sum(a[:2]==('single','warmup') for a in events),
            batch_warmups=sum(a[:2]==('batch','warmup') for a in events),single_calls=sum(a[1]=='plan_single' for a in events))
        single=[a for a in events if a[0]=='single']
        if variant=='plain':baseline=single
        else:
            assert single==baseline and out[variant]['batch_warmups']==0
            for obj in arms:
                obj.motion_gen_batch.plan_batch()
                obj.motion_gen_batch.plan_batch()
            assert stats==dict(standard=2,deferred=2,materialized=2)
            out['first_batch_fallback']=dict(stats)
    out.update({file.name:hashlib.sha256(file.read_bytes()).hexdigest()for file in (source,lazy)})
    return out

def logged_first_solve(folder):
    obs=[]
    after_first=[]
    # Only completions in the six original-speed waves. Logger fires at 60 s,
    # so this is a selectively recorded slow subset, never an unbiased average.
    for wave in (folder/'scores/reactive').glob('clients-*'):
        snap=json.loads((wave/'current.json').read_bytes())
        if snap['target'] not in (24,72,96) or snap['done']!=snap['target']:continue
        for path in wave.glob('*.log'):
            n=0
            for line in path.read_text(errors='ignore').splitlines():
                if line.startswith('start '):n+=1
                if not line.startswith('ee-plans ') or "'solved': 1," not in line:continue
                dt=ast.literal_eval(line[line.index('{'):])['solved_seconds']
                obs.append(dt)
                if n>1:after_first.append(dt)
    return dict(first_single_events=len(obs),observed_median_seconds=median(obs),after_first_start=len(after_first),
                after_first_observed_median_seconds=median(after_first),conditional_log_interval_s=60)

if __name__=='__main__':
    import sys
    resp=dict(cpu_contract=contract(Path(sys.argv[1]),Path(sys.argv[2])),original_logs=logged_first_solve(Path(sys.argv[3])))
    print(json.dumps(resp,allow_nan=False))
