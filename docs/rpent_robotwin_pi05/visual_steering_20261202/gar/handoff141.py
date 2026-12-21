"""Reuse verified scene138 save/return. Test real grouped evaluation and the one-step update."""
from pathlib import Path
import sys, os, subprocess, json, time
from gar_priority117 import B, OPS, ENV, STATE, PY, save, read, status
from gar_guard130e import bounded
from timing137_gate import probe
from size_runtime import setting
folder=Path(__file__).resolve().parent
g=STATE/'cabinet-priority/gar117'
direct=g/'endpoint141'

def compare(job):
    status('handoff141',task='put_object_cabinet',cards=[5,6],resume=step)
    def eligible():
        r=read(STATE/'queue.json')
        return r['stage']=='handoff141' and r['pid']==os.getpid() and ctx['latest'](job)==step
    def evaluate(seconds):
        return bounded([PY,'-Bu',str(folder/'group141.py'),'test',str(OPS),str(folder/'paired')],540)
    def train(seconds):
        env=dict(ENV,PYTHONPATH=':'.join(map(str,[direct,B/'training',B/'rlinf',OPS])),
                 HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        return subprocess.call([setting('--pi05-python'),'-Bu',str(direct/'endpoint141_run.py'),'run'],
                               env=env,cwd=B)
    phases = {'group':evaluate, 'student':train}
    for name in selected:
        run = phases[name]
        start=time.time()
        if not eligible():return
        print(time.ctime(),name,flush=True)
        result=probe(eligible,run)
        save(folder/(name+'.json'),dict(result,elapsed=time.time()-start))
        print(time.ctime(),name,result,flush=True)

if __name__=='__main__':
    mode,step,identity=sys.argv[1],int(sys.argv[2]),json.loads(sys.argv[3])
    selected=sys.argv[4:] or ['group','student']
    if not set(selected) <= {'group','student'} or len(selected)!=len(set(selected)):
        raise ValueError('Use group, student or both once')
    assert step%500==0 and 0<step<30000 and folder.parent==g
    src=(folder/'scene138.py').read_text()
    for old,new in [('/scene138"', '/'+folder.name+'"'),('"grasp"','"open"'),('slot3-grasp-','slot3-open-'),
                    ('TARGET = 28000',f'TARGET = {step}'),('TEST = OPS / "gar_scene135.py"','TEST = WORK / "group141.py"')]:
        assert old in src
        src=src.replace(old,new)
    ctx={'__name__':'handoff141','__file__':__file__}
    exec(compile(src,'scene138.py','exec'),ctx)
    ctx['compare']=compare
    ctx['main'](mode,identity)
