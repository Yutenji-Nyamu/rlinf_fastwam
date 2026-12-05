"""Drain only this collector, then let its existing owner restart the new scheduler.

Run as chenyiteng after deploying and CPU-checking parallel_natural_collection.py.
No active episode is killed: if draining cannot finish within the existing
recovery budget, the old coordinator is resumed with its plan unchanged.
"""
import hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path

B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
RECEIPT=B/'results/global-collection-transition-1205.json'
MODE='global_natural_then_recovery'
CHILD='RPENT_GLOBAL_COLLECTION_DRAIN_CHILD'
ACTIVE=('natural_failure_pipeline.py','agent_collect.py','agent_smoke.py',
        'behavior_recovery_smoke.py','env_server.py')


def save(value):
    temporary=RECEIPT.with_suffix('.next')
    temporary.write_text(json.dumps(value,indent=2));temporary.replace(RECEIPT)


def processes():
    rows={}
    for p in Path('/proc').glob('[0-9]*'):
        try:
            if p.stat().st_uid!=os.getuid():continue
            s=(p/'stat').read_text().rsplit(')',1)[1].split()
            if s[0]=='Z':continue
            rows[int(p.name)]=dict(ppid=int(s[1]),start_ticks=int(s[19]),
                cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode())
        except (FileNotFoundError,ProcessLookupError,PermissionError):pass
    return rows


def same(rows,pid,identity):
    return pid in rows and all(rows[pid][k]==identity[k] for k in ('cmd','start_ticks'))


def descendants(rows,pid):
    result={pid}
    while True:
        expanded=result|{p for p,r in rows.items() if r['ppid'] in result}
        if expanded==result:return result
        result=expanded


def main():
    planpath=B/'collection-queue.json';source=B/'inference/parallel_natural_collection.py'
    plan=json.loads(planpath.read_text())
    if os.environ.get(CHILD)!='1':
        assert plan['physical_gpus']==[5,6]
        assert plan['envs_per_gpu']==16 and plan['recovery_envs_per_gpu']==10
        assert "SCHEDULER_MODE='global_natural_then_recovery'" in source.read_text()
        rows=processes()
        roots=[p for p,r in rows.items() if str(source)+' --plan '+str(planpath) in r['cmd']]
        assert len(roots)==1, f'Expected one exact collector, found {roots}'
        pid=roots[0];identity=rows[pid]
        # A previous helper must not own an ongoing drain of this process.
        if RECEIPT.exists():
            old=json.loads(RECEIPT.read_text())
            helper=old.get('helper_pid')
            assert not (old.get('state')=='draining' and helper in rows), 'Drain already running'
        record=dict(time=time.time(),state='draining',coordinator=pid,identity=identity,
            plan=str(planpath),scheduler=MODE,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            natural_envs_per_gpu=16,recovery_envs_per_gpu=10,
            drain_seconds=plan['recovery_attempts']*(plan['recovery_timeout_seconds']+30)+300)
        os.kill(pid,signal.SIGSTOP)
        try:
            save(record)
            with (B/'results/global-collection-transition-1205.log').open('a') as log:
                child=subprocess.Popen([sys.executable,'-uB',str(Path(__file__).resolve())],
                    env={**os.environ,CHILD:'1'},stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            record['helper_pid']=child.pid;save(record)
        except BaseException:
            if same(processes(),pid,identity):os.kill(pid,signal.SIGCONT)
            raise
        print(json.dumps(record));return
    # Parent publishes helper_pid before this helper may replace the receipt.
    for _ in range(50):
        record=json.loads(RECEIPT.read_text())
        if record.get('helper_pid')==os.getpid():break
        time.sleep(.1)
    else:
        if same(processes(),record['coordinator'],record['identity']):
            os.kill(record['coordinator'],signal.SIGCONT)
        raise RuntimeError('Drain helper was not published by its parent')
    pid=record['coordinator'];identity=record['identity']
    deadline=time.monotonic()+record['drain_seconds'];handed_over=False
    try:
        while True:
            rows=processes();assert same(rows,pid,identity), 'Collector identity changed during drain'
            tree=descendants(rows,pid)
            active=[p for p in tree if any(name in rows[p]['cmd'] for name in ACTIVE)]
            if not active:break
            if time.monotonic()>deadline:
                record.update(state='drain_budget_reached_resumed',active=active,time=time.time())
                save(record);return
            time.sleep(5)
        # The paused parent cannot launch a new trial or overwrite this plan.
        plan=json.loads(planpath.read_text())
        assert plan['physical_gpus']==[5,6]
        assert plan['envs_per_gpu']==16 and plan['recovery_envs_per_gpu']==10
        plan.update(scheduler_mode=MODE,recover_after_each_task=False)
        temporary=planpath.with_suffix('.next')
        temporary.write_text(json.dumps(plan,indent=2));temporary.replace(planpath)
        stopped=[]
        for child in tree-{pid}:
            current=processes()
            if same(current,child,rows[child]):
                os.kill(child,signal.SIGTERM);stopped.append(child)
        time.sleep(2)
        if same(processes(),pid,identity):
            os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
        handed_over=True
        record.update(state='handed_to_existing_owner',time=time.time(),stopped_subtree=stopped+[pid],
            healthy_episode_children_interrupted=0)
        save(record);print(json.dumps(record))
    except BaseException as error:
        record.update(state='drain_error_resumed',time=time.time(),error=repr(error));save(record)
        raise
    finally:
        if not handed_over and same(processes(),pid,identity):os.kill(pid,signal.SIGCONT)


if __name__=='__main__':main()
