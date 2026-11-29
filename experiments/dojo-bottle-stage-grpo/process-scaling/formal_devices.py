"""Sample the first formal update; the training processes do not consume this file."""
from pathlib import Path
import json, os, re, subprocess, sys, time

root=Path(sys.argv[1]);plan=json.loads((root/"plan.json").read_text())
ck=Path(plan["run"])/"bottles-stage-grpo/checkpoints"
def read(path):
    try:return json.loads(path.read_bytes())
    except (OSError,ValueError):return {}
with (root/"first-update-devices.jsonl").open("a") as f:
    start=time.monotonic()
    inspected=set()
    while time.monotonic()-start<10800 and not list(ck.glob("global_step_*/dojo-complete.json")):
        try:
            now=time.time()
            cards=subprocess.check_output(["nvidia-smi","-i","5,6","--query-gpu=index,memory.used,memory.total,utilization.gpu","--format=csv,noheader,nounits"],text=True,timeout=4)
            rows={row[0]:row[1:] for row in (list(map(int,l.split(","))) for l in cards.splitlines())}
            states={g:read(root/f"native-g{g}/progress.json") for g in (5,6)}
            rec=dict(time=now,cards=rows,mode={g:read(root/f"native-g{g}/reset-audit.json").get("mode") for g in (5,6)},
                     phases={g:[p.get("phase"),max(p.get("counts") or [0])] for g,p in states.items()})
            expected={pid:g for g in (5,6) for pid in read(root/f"native-g{g}/active-shards.json").get("pids",[]) if Path("/proc",str(pid)).exists()}
            if set(expected)-inspected:
                # Only retain entries for these named native simulator processes.
                lines=subprocess.check_output(["nvidia-smi"],text=True,timeout=4)
                identities=[]
                for gpu,pid,kind,mem in re.findall(r"\|\s*(\d+)\s+(?:N/A|\d+)\s+(?:N/A|\d+)\s+(\d+)\s+([CG+]+)\s+[^\n]*?\s(\d+)MiB",lines):
                    if int(pid) in expected:
                        identities.append([int(pid),expected[int(pid)],int(gpu),kind,int(mem)])
                inspected.update(i[0] for i in identities)
                if identities:rec['confirmed_shards']=identities
            f.write(json.dumps(rec)+"\n");f.flush()
        except (OSError,ValueError,subprocess.SubprocessError):
            pass
        time.sleep(4)
