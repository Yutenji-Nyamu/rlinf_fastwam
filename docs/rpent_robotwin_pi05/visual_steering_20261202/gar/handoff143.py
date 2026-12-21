"""Replace the incomplete 89-demo run at the next durable boundary, then return to slot 3."""
from pathlib import Path
import json, os, signal, subprocess, time, sys
from gar_priority117 import B, STATE, OPS, PY, ENV, ended, identify, read, lock, save, status

HERE = Path(__file__).resolve().parent
ROOT = STATE / 'cabinet-priority/gar117'
OLD = ROOT / 'queue142'
RECORD = ROOT / 'recovery142'
JOB = Path(read(ROOT/'finished.json')['raw']).parents[2]/'gar142-one'
LOG = OLD / 'gate.log'


def active():
    q = read(STATE/'queue.json')
    ticket = read(OLD/'request.json')
    top = q['pid']
    assert q['stage']=='gar142_training' and q['cards']==[5,6] and q['directory']==str(JOB)
    assert ticket['controller']==top and ticket['target']==q['resume']==10000
    cmd = ['python3','-Bu',OLD/'queue142.py','arm','10000',json.dumps(ticket['identity']),'--capture']
    parent, ts = identify(top,cmd,LOG)
    assert parent==1
    proc=Path('/proc')/str(top)
    assert {STATE/'owner.lock',OLD/'handoff.lock'} <= {fd.resolve() for fd in (proc/'fd').iterdir()}
    masks=[int(s.split()[1],16) for s in (proc/'status').read_text().splitlines()
           if s.startswith(('SigIgn:','SigBlk:','SigCgt:'))]
    assert len(masks)==3 and not any(x & (1 << (signal.SIGTERM-1)) for x in masks)
    launch=max(JOB.glob('launches/*/driver-identity.json')).parent
    info=read(launch/'driver-identity.json')
    assert info['physical_gpus']==[5,6] and info['namespace']=='VisualSteeringSftOne142' and info['uid']==os.getuid()
    cmd=[PY,'-Bu',launch/'acceptance_driver.py','--config-dir',launch,'--config-name','size_ranking',
         '--runtime',B/'rlinf','--receipt-dir',launch,'--namespace',info['namespace']]
    mid, ds=identify(info['pid'],cmd,launch/'driver.log')
    assert ds==info['start']
    p, ms=identify(mid,[PY,'-Bu',ROOT/'train142/train142.py','run'],LOG)
    assert p==top and not (OLD/'returned.json').exists()
    assert not (JOB.parent/'gar143-one').exists()
    return dict(ids=[top,mid,info['pid']],starts=[ts,ms,ds],launch=str(launch))


def completed(step):
    cp=JOB/'checkpoints'/f'global_step_{step}'
    marker=read(cp/'size_complete.json')
    assert marker['stage']==JOB.name and marker['step']==step and marker['bytes']>8_000_000_000
    assert read(cp/'size_policy.json')['step']==step
    assert (cp/'actor/model_state_dict/full_weights.pt').stat().st_size>0
    return marker


def pipeline():
    from size_runtime import environment
    for card in (5,6):
        env=environment(card)
        assert int(read(Path(env['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['physical_gpu'])==card
    assert ENV['CUDA_VISIBLE_DEVICES']=='5,6'
    status('gar143_capture',task='put_object_cabinet',cards=[5,6],resume=10000)
    for _ in range(60):
        avail=subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=memory.free','--format=csv,noheader,nounits'])
        if min(map(int,avail.split()))>=60000:break
        time.sleep(1)
    else:raise RuntimeError('GPU handoff not ready')
    subprocess.run([sys.executable,'-Bu',str(RECORD/'route142_capture.py'),'--cards','5,6',
                    '--lanes-per-card','2','--max-seconds','520'],cwd=OPS,check=True)
    from cabinet_collect113 import cpu_env, setting
    env=cpu_env()
    env.update(JAX_PLATFORMS='cpu',RLINF_CODE_WORKING_DIR=str(B/'rlinf'))
    for name in ('route142_pack.py','route142_check.py'):
        subprocess.run([setting('--pi05-python'),'-Bu',str(RECORD/name)],cwd=B/'rpent',env=env,check=True)
    assert read(RECORD/'route142_check.json')['all_budget_checks']==6225
    status('gar143_preflight',task='put_object_cabinet',cards=[5,6],resume=10000)
    for _ in range(300):
        if (HERE/'staged.json').exists():break
        time.sleep(2)
    else:raise RuntimeError('deployment incomplete')
    import run143
    run143.run()


def main(arm):
    assert __debug__ and HERE==ROOT/'queue143'
    first=active()
    last=read(JOB/'retention118.json')['latest']
    completed(last)
    step=last+500
    print('verified',first,'next',step,flush=True)
    if not arm:return
    with (HERE/'handoff.lock').open('a') as guard:
        lock(guard)
        top,mid,driver=fds=[os.pidfd_open(pid) for pid in first['ids']]
        assert active()==first and not any(map(ended,fds))
        with (HERE/'request.json').open('x') as f:
            json.dump(dict(**first,controller=os.getpid(),target=step,time=time.time()),f)
        while read(JOB/'retention118.json')['latest']<step:
            assert not ended(driver,160) and not ended(mid) and not ended(top)
        assert read(JOB/'retention118.json')['latest']==step and active()==first
        save(HERE/'saved.json',dict(time=time.time(),**completed(step)))
        signal.pidfd_send_signal(top,signal.SIGTERM)
        assert ended(top,15000)
        with (STATE/'owner.lock').open('a') as owner:
            lock(owner)
            signal.pidfd_send_signal(driver,signal.SIGTERM)
            while not ended(driver,5000):pass
            while not ended(mid,5000):pass
            try:
                assert read(Path(first['launch'])/'outcome.json')['cleanup_completed']
                save(HERE/'clean.json',dict(time=time.time(),**completed(step)))
                pipeline()
            finally:
                owner.close()
                with (STATE/'cabinet-controller.log').open('ab') as f:
                    p=subprocess.Popen([PY,'-uB',str(OPS/'size_experiment_queue.py')],cwd=B,env=ENV,
                                       stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
                save(HERE/'returned.json',dict(time=time.time(),pid=p.pid,checkpoint=10000))


if __name__=='__main__':
    assert sys.argv[1] in ('check','arm')
    main(sys.argv[1]=='arm')
