"""A bounded foreground experiment, serialized on the two assigned GPUs. All stages resume from receipts."""
from pathlib import Path
import sys,os,subprocess,time,json,fcntl,traceback
A=Path(__file__).resolve().parent;G=A.parents[1];W=G/'handoff182'
B=G.parents[2];D=A.parent/'multi181'
sys.path[:0]=[str(A.parent),str(B/'ops')]
from run152 import JOBS,PY
from switch155 import read,write
from handoff158 import Q
from eval182 import TASKS,idle
MARK='182-foreground-preflight'
def stage(name,**kw):
    r=dict(name=name,local=time.strftime('%m-%d %H:%M:%S'),pid=os.getpid(),time=time.time(),**kw)
    write(A/'foreground.json',r)
    with (A/'foreground.jsonl').open('a')as f:print(json.dumps(r),file=f)
    print(r,flush=True)
    if name not in ('pause','error','exception'):
        assert read(Q)['stage'].startswith('gar182_')
        write(Q,dict(r,stage='gar182_'+name,cards=[5,6],order=read(A/'priority.json')['schedule']))
def call(name,script,*args,cpu=False):
    if (A/'hold.pipeline').exists():raise InterruptedError(name)
    stage(name,entry=script,args=list(args))
    env={**os.environ,'GAR_RECORD_SPP':'8','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    if cpu:
        env.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',USE_TF='0',JAX_PLATFORMS='cpu',
            PYTHONPATH=os.pathsep.join(str(f)for f in (G/'train174-32-12',G/'apply141',G/'eval174ext',G/'native141',
                 B/'ops',B/'inference',B/'training',B/'rlinf',B/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar')))
    else:idle()
    def invoke():
        if name in ('learn_joint','learn_single') and read(Q).get('pid')!=os.getpid():
            stage(name,entry=script,args=list(args),retry=True)
        with (A/(name+'.log')).open('ab')as log:
            proc=subprocess.Popen([PY,'-Bu',str(A/script),*map(str,args)],cwd=A,env=env,stdout=log,stderr=log)
            (A/(name+'.pid')).write_text(str(proc.pid))
            return proc.pid,proc.wait()
    if name in ('learn_joint','learn_single'):
        from guard182 import run
        status=run(args[0],invoke)
    else:status=invoke()[1]
    if status:raise RuntimeError((script,status,name))
def adopt_bank():
    # The earlier capture process holds no GPUs until the screen releases both boards.
    stage('banks',progress='current.json')
    with (A/'bank.lock').open('a+') as f:fcntl.flock(f,fcntl.LOCK_EX)
    old=A/'record.pid'
    flag=A/'hold.frames'
    if flag.exists()and flag.read_text()==MARK:
        if old.is_file():
            p=Path('/proc')/old.read_text().strip()/'cmdline'
            for n in range(35):
                if not p.exists() or b'shoot182.py'not in p.read_bytes():break
                time.sleep(1)
            else:raise RuntimeError('Previous rollout ownership pending')
        flag.unlink()
    if (A/'pause').exists()and (A/'pause').read_text()==MARK:(A/'pause').unlink()
    assert not(A/'pause').exists() and not flag.exists()
def ready_banks():
    return all((D/'tasks'/k/'bank.json').is_file()and len(read(D/'tasks'/k/'bank.json')['seeds'])==192 for k in TASKS)
def prep():
    adopt_bank()
    if not (W/'eval-profile.json').exists():
        # A failed pilot cannot take the expert screen down with it.
        try:call('matchpilot','eval182.py','bench','throughput-check')
        except RuntimeError as exc:stage('exception',part='matchpilot',error=repr(exc))
    if not ready_banks():call('resume_banks','bank182.py')
    assert ready_banks()
    if not (W/'eval-profile.json').exists():call('matchpilot','eval182.py','bench','throughput-check')
    if not (W/'task-probe/passed.json').exists():call('probe_five','eval182.py','dry','task-probe')
    if not(A/'recorded.json').exists():
        if not(A/'timed182.json').exists():call('filmtest','concurrency182.py')
        per=read(A/'timed182.json')['selected']
        call('shoot','shoot182.py','study.json',per)
    assert read(A/'recorded.json')['pool']=='study.json'
def train_and_eval(mode):
    from budget182 import length
    desired=length(mode)
    job=JOBS/('gar182-five'if mode=='joint'else 'gar182-drawer')
    h=W/mode;assert read(W/'throughput.json')['width']==32
    if not (h/'draws32.json').exists():call('pool_'+mode,'pool182.py',mode,'study.json'if mode=='joint'else '',32,cpu=True)
    survey=read(h/'population.json')
    assert survey['episodes']==(2713 if mode=='joint'else 604)and survey['starts']==(599695 if mode=='joint'else 140578)
    assert read(h/'draws32.json')['steps']==desired
    final=job/'retention118.json'
    if not final.exists()or read(final)['latest']<desired:call('learn_'+mode,'train182.py',mode)
    assert read(final)['latest']==desired
    if not(h/'scores/done.json').exists():call('score_'+mode,'eval182.py',mode)
    assert read(h/'scores/done.json')['rollouts']==(5760 if mode=='joint'else 1152)
    if not(h/'follow/done.json').exists():call('follow_'+mode,'follow182.py',mode)
def main():
    assert (D/'pause').exists()and read(D/'current.json')['phase']=='paused'
    with (A/'foreground.lock').open('a+')as f:
        fcntl.flock(f,fcntl.LOCK_NB|fcntl.LOCK_EX)
        try:
            if not (A/'recorded.json').exists():prep()
            train_and_eval('joint')
            train_and_eval('single')
            stage('research_done')
        except Exception:
            stage('error',message=traceback.format_exc()[-620:]);raise
if __name__=='__main__':main()
