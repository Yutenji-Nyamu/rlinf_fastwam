"""Bounded cost/ownership inspection of the running visual collection."""
import json,os,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50/natural-rollouts')
out=dict(time=time.time(),processes=[],timings=[],recent_steps=[],export='')
for p in Path('/proc').glob('[0-9]*'):
    try:
        if p.stat().st_uid!=os.getuid():continue
        cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
        if not any(t in cmd for t in ['robots/robotwin/env_server.py','parallel_natural_collection.py','robotwin.env_server','agent_collect.py']):continue
        st=(p/'stat').read_text().rsplit(')',1)[1].split()
        env=(p/'environ').read_bytes().split(b'\0')
        selected={k.decode():v.decode(errors='replace') for line in env if b'=' in line for k,v in [line.split(b'=',1)] if k in [b'RPENT_RECOVERY_RECORD_DIR',b'CUDA_VISIBLE_DEVICES']}
        out['processes'].append(dict(pid=int(p.name),ppid=int(st[1]),pgid=int(st[2]),state=st[0],cmd=cmd,env=selected))
    except (FileNotFoundError,PermissionError,ProcessLookupError):pass
for p in sorted(D.glob('*/seed-*/policy/native_steps/capture-timing.jsonl'),key=lambda p:p.stat().st_mtime,reverse=True)[:6]:
    rows=[json.loads(l) for l in p.read_text().splitlines()]
    values=[v for r in rows for v in r['capture_action_write_seconds']]
    out['timings'].append(dict(path=str(p),steps=len(values),mean_seconds=[sum(v[i] for v in values)/len(values) for i in range(3)]))
for p in sorted(D.glob('*/seed-*/policy/native_steps/policy/steps.jsonl'),key=lambda p:p.stat().st_mtime,reverse=True)[:8]:
    files=sorted(p.parent.glob('step-*.npz'))
    if not files:continue
    stamps=[f.stat().st_mtime for f in files[-50:]]
    out['recent_steps'].append(dict(path=str(p),actions=len(files),age_s=time.time()-stamps[-1],
        seconds_per_action=(stamps[-1]-stamps[0])/max(1,len(stamps)-1)))
log=B/'results/multi-review-export.log'
if log.exists():out['export']=log.read_text()[-700:]
print(json.dumps(out))
