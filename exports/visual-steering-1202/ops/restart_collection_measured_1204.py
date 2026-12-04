"""Restart only this collection subtree, retaining every completed/partial record."""
import json,os,signal,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
def processes():
    rows={}
    for p in Path('/proc').glob('[0-9]*'):
        try:
            if p.stat().st_uid!=os.getuid():continue
            st=(p/'stat').read_text().rsplit(')',1)[1].split()
            if st[0]=='Z':continue
            rows[int(p.name)]=dict(ppid=int(st[1]),pgid=int(st[2]),cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode())
        except (FileNotFoundError,ProcessLookupError,PermissionError):pass
    return rows
rows=processes();roots=[pid for pid,r in rows.items() if f'{B}/inference/parallel_natural_collection.py --plan {B}/collection-queue.json' in r['cmd']]
assert len(roots)==1,roots
root=roots[0];assert rows[root]['pgid']==root
desc={root}
for _ in range(20):desc|={pid for pid,r in rows.items() if r['ppid'] in desc}
assert os.getpid() not in desc
planpath=B/'collection-queue.json';plan=json.loads(planpath.read_text());assert plan['physical_gpus']==[5,6]
oldwidth=plan['envs_per_gpu'];plan['envs_per_gpu']=2
(B/'results/collection-plan-before-throughput-fix-1204.json').write_text(planpath.read_text())
planpath.write_text(json.dumps(plan,ensure_ascii=False,indent=2))
p=B/'inference/parallel_natural_collection.py';s=p.read_text();s=s.replace("'RPENT_SHARED_POLICY':'1','OMP_NUM_THREADS'", "'RPENT_SHARED_POLICY':'1','RPENT_CAPTURE_TIMING':'1','OMP_NUM_THREADS'")
compile(s,str(p),'exec');p.write_text(s)
# Freeze the coordinator so it cannot start replacement children during cleanup.
os.kill(root,signal.SIGSTOP)
for pid in sorted(desc-{root},reverse=True):
    try:os.kill(pid,signal.SIGTERM)
    except ProcessLookupError:pass
time.sleep(10)
surviving=processes()
for pid in desc-{root}:
    if pid in surviving and surviving[pid]['cmd']==rows[pid]['cmd']:
        try:os.kill(pid,signal.SIGKILL)
        except ProcessLookupError:pass
os.kill(root,signal.SIGTERM);os.kill(root,signal.SIGCONT)
receipt=dict(time=time.time(),old_envs_per_gpu=oldwidth,new_envs_per_gpu=2,
    coordinator=root,stopped_processes=sorted(desc),
    retained_completed=True,agent_timeout_seconds=plan['agent_timeout_seconds'],
    native_action_budgets_changed=False,physical_gpus=[5,6],
    restart='Existing visual-priority owner retries after its normal 30-second delay')
(B/'results/collection-throughput-restart-1204.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
