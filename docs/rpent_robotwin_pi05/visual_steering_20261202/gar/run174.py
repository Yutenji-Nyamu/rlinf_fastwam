"""GAR174 only. Keep the existing pair lease, checkpoint rotation and OOM-resume path."""
import time,contextlib,fcntl,subprocess,os,sys,shutil,traceback,math
from unittest.mock import patch
from build174 import T,A,W,J,M,G,B,read,write,test,PY,ENV
from handoff158 import Q,idle
from rescue166 import verified,memory_error
import serve159 as svc,maps174,switch155
def mark(phase,**args):
    d=dict(time=time.time(),pid=os.getpid(),stage='gar174_'+phase,cards=[5,6],task='put_object_cabinet',window=100,**args)
    print(time.ctime(),d,flush=True)
    write(W/'running.json',d);write(Q,d)
    with (W/'history.jsonl').open('a')as f:print(__import__('json').dumps(d),file=f)
def train():
    assert read(W/'sampling174.json')['lost']==0 and read(T/'read159.json')['n']==96
    assert shutil.disk_usage(J.parent).free>60*2**30
    shutil.copyfile(T/'style_data152.py',W/'style_data159.py')
    shutil.copyfile(M/'short158.json',W/'short158.json')
    original=maps174.lease
    @contextlib.contextmanager
    def lease(h):
        while maps174.available()<read(h/'map.json')['gib']+96:time.sleep(15)
        with original(h)as x:yield x
    def probe(h,w,l):
        d=original_probe(h,w,l)
        r=read(h/'passed143.json')
        assert max(x.get('marker',0) for x in r['updates'])>0
        assert max(d['reserved'])<79.6 and d['windows_s']>0
        print('H100 PROBE',d,flush=True)
    original_probe=svc.probe
    with patch.multiple(svc,M=W,W=W,J=J,O=W/'style-selection159',directory=lambda w,l:T,
                        mark=mark,maps159=maps174,trial=lambda h,args:test(args[0]),probe=probe),patch.object(maps174,'lease',lease):
        if svc.endstep()<100000:svc.train(32,12)
        return svc.paths()
def main():
    previous=read(Q)
    assert previous['stage']=='gar171_returned' or previous['stage'].startswith('gar174_')
    if not (W/'previous.json').exists():write(W/'previous.json',previous)
    idle()
    mark('preflight')
    switch155.W=W
    switch155.monitor('telemetry')
    write(W/'queue174.json',dict(pair=[5,6],train=[100000,32,12],horizon=100,
          select=[100000,'best_distinct',90000],closed_loop=['normal x3','fast, careful, lift_high @ lowest loss'],seeds=192,
          follow='one paired suite with near and distant targets',next=[]))
    for attempt in range(2):
        try:
            models=train()
            break
        except Exception:
            msg=traceback.format_exc()
            logs=sorted(J.glob('launches/*/driver.log'))
            if logs:
                with logs[-1].open('rb') as f:
                    f.seek(max(0,logs[-1].stat().st_size-180000));msg+=f.read().decode(errors='replace')
            if attempt or not memory_error(msg):raise
            idle()
            if (J/'retention118.json').exists():verified(J)
            mark('resume',detail=msg[-320:])
    assert read(W/'eval174.json')['episodes']==1152
    mark('eval',checkpoints=[p.name for p in models],groups=6,lanes=24)
    with patch.object(svc,'W',W):proc=svc.background('reply174.py',['score',*models])
    rc=subprocess.call([PY,'-Bu',M/'eval174.py','run',*models],cwd=B,env=dict(ENV,CUDA_VISIBLE_DEVICES='5,6'))
    assert proc.wait()==0 and rc==0
    assert read(W/'style-selection159/overall.json')['episodes']==1152
    mark('complete',episodes=1152)
if __name__=='__main__':
    with (Q.parent/'owner.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main()
        except Exception:
            if read(Q).get('pid')==os.getpid():mark('error',error=traceback.format_exc()[-600:])
            raise
