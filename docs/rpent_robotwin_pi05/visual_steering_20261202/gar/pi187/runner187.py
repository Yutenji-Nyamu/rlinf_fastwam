"""Run only after the X panel returns the original exclusive owner lease."""
from deck187 import *
import fcntl,traceback
import start185 as base
import finalpanel185 as panel
import durable185 as savepoint
import switch128 as owner
from production185 import B,PY,job as prior_job
from unittest.mock import patch
job=prior_job.parent/'gar187-five'
def plan():
    spec=read(D/'production.json')
    assert all(sha(D/k)==v for k,v in spec['code'].items())
    assert sha(D/'production.json')==read(T/'verified.json')['recipe']
    assert sha(J/'dense158/manifest159.json')==spec['data']['manifest']
    assert hashlib.sha256(np.load(J/'draws64.npy').astype('<i4').tobytes()).hexdigest()==spec['data']['draw_sha']
    assert spec['batch']==64 and spec['updates']==125000
    assert read(W/'pi185/labels185.json')['keys']==651034
    assert read(J/'draws64.json')['max_gib']+96<1500
    edges=read(J/'draws64.json')['edges']
    assert edges[0]==0 and edges[-1]==125000
    return edges
def stage(phase,part,at,stop,**extra):
    owner.stage('pi187_wait' if phase=='wait' else 'pi187_train',phase=phase,part=part,at=at,
                to=stop,batch=64,steps=125000,**extra)
def bind():
    original_stage=owner.stage
    def report(name,**data):
        return original_stage('pi187_trained' if name=='pi185_trained' else name,**data)
    owner.stage=report
    base.D,base.J,base.P,base.job=D,J,T,job
    base.plan,base.stage=plan,stage
    base.environment=lambda:env('5,6')
    savepoint.JOB=job.name
    savepoint._recover=savepoint._bind()
    panel.JOB,panel.P,panel.OUT=job,T,T/'final'
    # Scores' default argument was captured by the old module.
    old=panel.scores
    panel.scores=lambda steps,rev,size:old(steps,rev,size,panel.OUT/'normal')
def audit():
    owner.receipts();plan()
    assert not job.exists() and base.progress()==0 and not (T/'entered.json').exists()
    assert base.environment()['GAR185_HOME']==str(W)
    assert panel.model(125000)==job/'checkpoints/global_step_125000'
    assert len(panel.check())==5
    print('PI187_AUDIT_OK',job.name,'new step 0; 125000/64; save 500; no mid; final 5x48',flush=True)
def main():
    bind()
    if sys.argv[1:]==['check']:return audit()
    assert sys.argv[1:] in (['take'],['resume'])
    resume=sys.argv[1]=='resume'
    if not resume:
        audit()
        assert read(T/'handoff.json')['x_completed'] and read(T/'handoff.json')['pid']==os.getpid()
    with (A/'foreground.lock').open('a+')as fg:
        fcntl.flock(fg,fcntl.LOCK_EX|fcntl.LOCK_NB)
        owner.idle()
        (A/'run182.pid').write_text(str(os.getpid()))
        owner.save(A/'foreground.json',dict(name='handoff187',pid=os.getpid(),time=time.time()))
        old=read(A/'priority.json')
        remaining=old['schedule'][next(i for i,r in enumerate(old['schedule']) if r.startswith('pi187 ')):]
        owner.save(A/'priority.json',dict(old,stage='pi187',schedule=remaining))
        owner.stage('pi187_prepare',resume=resume)
        try:
            with owner.exclusive():
                if not resume:write(T/'entered.json',dict(time=time.time(),pid=os.getpid(),step=0))
                base.train()
                owner.stage('pi187_eval',checkpoints=panel.candidates(),size=48)
                while True:
                    try:
                        panel.evaluate(48)
                        break
                    except Exception as err:
                        if not owner.transient(1,str(err)):raise
                        owner.idle()
                        time.sleep(30)
                assert read(panel.OUT/'done48.json')['rollouts']==1680
            owner.stage('research_done',replacement='pi187')
        except BaseException:
            write(T/'error187.json',dict(time=time.time(),detail=traceback.format_exc()[-1400:]))
            owner.stage('pi187_attention',error=traceback.format_exc()[-250:])
            raise
    import tail182 as tail
    def eligible():
        return (read(owner.Q)['stage']=='gar182_research_done' and read(A/'foreground.json').get('replacement')=='pi187'
                and read(panel.OUT/'done48.json')['rollouts']==1680 and not any(A.glob('hold.*'))
                and tail.prior() in ('queued_blocked_native_vulkan_and_assets','finished','complete','completed'))
    tail.eligible=eligible
    if eligible():tail.handoff()
if __name__=='__main__':main()
