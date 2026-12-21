"""One verified handoff. Reuse scene138 ownership, save and finally-resume checks."""
import os,sys,time,json,subprocess
from pathlib import Path
from gar_priority117 import B, OPS, ENV, STATE, PY, save, read, status
from gar_guard130e import bounded
from timing137_gate import probe
from size_runtime import environment, setting
folder=Path(__file__).resolve().parent
g=STATE/"cabinet-priority/gar117"
teacher=Path(read(g/'raw-selection/selected.json')['checkpoint'])
assert teacher.name=='global_step_50000' and teacher.parent.parent.name=='gar117-raw'
assert read(teacher/"size_complete.json")["step"]==50000

def bench(cpu):
    card=5
    if cpu: return
    env=environment(card)
    env.update(PYTHONPATH=env['PYTHONPATH']+':'+str(OPS)+':'+setting('--pi05-rlinf-repo'),
               JAX_PLATFORMS='cpu',TORCH_COMPILE_DISABLE='1',TORCHDYNAMO_DISABLE='1',
               HF_HUB_OFFLINE='1')
    os.chdir(B/'rpent')
    cmd=[setting('--pi05-python'),'-Bu',str(folder/'pilot140.py'),str(g),'cuda:0']
    os.execve(cmd[0],cmd,env)

def compare(job):
    # Bounded probes release their isolated process group. Evaluation uses the ordinary
    # foreground queue, ExitStack and its own per-worker timeouts, no short probe deadline.
    result={}
    status('gate140',task="put_object_cabinet",cards=[5,6],resume=step)
    def eligible():
        r=read(STATE/'queue.json')
        return r['stage']=='gate140' and r['pid']==os.getpid() and ctx['latest'](job)==step
    def run(s):
        for key,cmd,limit in (('pilot',[str(folder/'gate140.py'),'pilot'],165),
                              ('same',[str(folder/'same140.py'),'run',str(folder/'same')],390)):
            t=time.time()
            if not eligible():raise RuntimeError('queue changed')
            result[key]=dict(code=bounded([PY,'-Bu',*cmd],limit),seconds=time.time()-t)
            save(folder/'bench.json',result)
        return 0
    sample=probe(eligible,run)
    save(folder/'bench-exit.json',sample)
    if 'skipped' in sample or not eligible():return
    def evaluate(seconds):
        env=dict(ENV,PYTHONPATH=str(OPS)+':'+ENV['PYTHONPATH'])
        return subprocess.call([PY,'-Bu',str(folder/'one140.py'),'evaluate',str(folder/'before'),str(teacher)],cwd=B,env=env)
    save(folder/'eval-exit.json',probe(eligible,evaluate))

if __name__=='__main__':
    if sys.argv[1]=='pilot':bench(False)
    else:
        mode,step,identity=sys.argv[1],int(sys.argv[2]),json.loads(sys.argv[3])
        assert step%500==0 and 0<step<30000 and folder==g/'trial140'
        src=(folder/'scene138.py').read_text()
        for old,new in [('/scene138"', '/trial140"'),('"grasp"','"open"'),('slot3-grasp-','slot3-open-'),
                        ('TARGET = 28000',f'TARGET = {step}'),('TEST = OPS / "gar_scene135.py"','TEST = WORK / "one140.py"')]:
            assert old in src
            src=src.replace(old,new)
        ctx={'__name__':'save_and_resume140','__file__':__file__}
        exec(compile(src,'scene138.py','exec'),ctx)
        ctx['compare']=compare
        ctx['main'](mode,identity)
