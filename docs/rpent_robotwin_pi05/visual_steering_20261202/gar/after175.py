"""One supplemental queue entry. Only take the pair after run174 finishes all six original groups."""
import time,sys,fcntl,os,subprocess,traceback
from pathlib import Path
from build174 import G,W,J,M,B,PY,ENV,read,write
from handoff158 import Q,idle
from unittest.mock import patch
import serve159
PLAN=W/'next175.json'
OUT=W/'style-selection159'
def plan():
    base=read(W/'eval174.json')
    extra=read(W/'extra-plan175.json')
    assert base['episodes']==extra['episodes']==1152 and extra['cards']==[5,6]
    assert base['follow']==163 and [b['groups'] for b in extra['plans']]==[3,3]
    assert all((b['lanes'],b['episodes'])==(24,192) for b in base['plans']+extra['plans'])
    return dict(stage='gar175_waiting',pid=os.getpid(),time=time.time(),after='gar174_complete',
        cards=[5,6],lanes=24,task='put_object_cabinet',window=100,original=1152,additional=1152,
        total=2304,style_groups=12,steps=base['steps'],profiles=base['profiles'],follow_per_checkpoint=163,
        paired=dict(checkpoint='min_loss_distinct',cases=102,outputs=612,modes=['joint','separate','point-only'],points=[1,4,8]))
def run_cfg(checkpoint):
    paths=[G/'eval174ext',G/'native141',B/'ops',B/'inference',B/'training',B/'rlinf',B/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar']
    opts=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,paths)),CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',
         OMP_NUM_THREADS='5',MKL_NUM_THREADS='5',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',USE_TF='0')
    with (W/'cfg175.log').open('a')as log:
        return subprocess.Popen(['nice','-n','10',sys.executable,'-Bu',M/'cfg175.py',checkpoint,W/'cfg175.json'],
                                 env=opts,cwd=M,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
def mark(label,owner=False,**fields):
    rec=dict(plan(),stage='gar175_'+label,**fields)
    print(time.ctime(),rec,flush=True)
    write(PLAN,rec)
    if owner:write(Q,rec)
def main():
    assert read(Q)['stage'].startswith('gar174_') and not (OUT/'matrix175.json').exists()
    mark('waiting')
    while True:
        q=read(Q)
        if q['stage']=='gar174_complete':break
        if q['stage']=='gar174_error' or not q['stage'].startswith('gar174_'):
            mark('blocked',reason=q['stage']);return
        time.sleep(15)
    with (Q.parent/'owner.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if read(Q)['stage']!='gar174_complete':
            mark('blocked',reason='Owner changed');return
        try:
            assert read(OUT/'overall.json')['episodes']==1152
            with patch.object(serve159,'J',J):
                models=serve159.paths()
            for ck in models:
                assert (ck/'size_policy.json').is_file()
                assert read(W/f'{J.name}-{ck.name}-follow.json')['groups']==163
            idle()
            mark('eval',True,checkpoints=[m.name for m in models])
            cpu=run_cfg(models[1])
            rc=subprocess.call([PY,'-Bu',M/'eval175.py','run',*models],cwd=B,env=dict(ENV,CUDA_VISIBLE_DEVICES='5,6'))
            assert cpu.wait()==0 and rc==0
            assert read(OUT/'matrix175.json')['episodes']==2304
            cfg=read(W/'cfg175.json')
            assert (cfg['step'],cfg['count'],cfg['outputs'])==(models[1].name,102,612)
            mark('complete',True,episodes=2304)
        except Exception:
            mark('error',read(Q).get('pid')==os.getpid(),error=traceback.format_exc()[-500:]);raise
if __name__=='__main__':
    with (W/'owner175.lock').open('a+')as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
