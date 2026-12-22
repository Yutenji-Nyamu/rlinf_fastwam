"""Slot 3 saves and relinquishes the same pair of GPUs once. Return via scene138's owner finally."""
from pathlib import Path
import os,sys,json,time
m=Path(__file__).resolve().parent
g=m.parent
B=g.parents[2]
if os.environ.get('CUDA_VISIBLE_DEVICES')!='5,6':
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='5,6',PYTHONPATH=str(B/'ops'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    os.execve('/usr/bin/python3',['python3','-Bu',str(m/'gate149.py'),*sys.argv[1:]],env)
sys.path.insert(0,str(g/'apply141'))
from gar_priority117 import save,read
from run149 import validate,sequence
from timing137_gate import free_mib
work=g/'handoff149'
work.mkdir(exist_ok=True)
lease=read(m/'lease149.json')
target=lease['target']
src=(g/'apply141/scene138.py').read_text()
for a,b in [('/scene138"','/handoff149"'),('"grasp"','"open"'),('slot3-grasp-','slot3-open-'),('TARGET = 28000',f'TARGET = {target}'),('TEST = OPS / "gar_scene135.py"','TEST = WORK.parent/"review146"/"front149.py"')]:
    assert a in src,a
    src=src.replace(a,b)
ctx={'__name__':'gate','__file__':__file__}
exec(compile(src,'scene138.py','exec'),ctx)
def compare(job):
    for _ in range(60):
        free=free_mib(10)
        if min(free)>60000:break
        time.sleep(2)
    assert min(free)>60000 and ctx['latest'](job)==target
    save(work/'begin.json',dict(time=time.time(),free=free,checkpoint=target,order=['front48k','a','eval_a','b','eval_b','return']))
    try:
        sequence(target)
    except BaseException as exc:
        save(work/'exit.json',dict(time=time.time(),code=1,message=str(exc)[:512]))
        raise
    save(work/'exit.json',dict(time=time.time(),code=0))
ctx['compare']=compare
validate()
ctx['main']('check' if sys.argv[1]=='check' else 'arm',lease['ids'])
