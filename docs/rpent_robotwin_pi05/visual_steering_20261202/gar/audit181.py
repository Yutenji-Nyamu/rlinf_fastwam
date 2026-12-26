"""Compact, read-only snapshot of the serial schedule. No prompts, paths, PIDs or frames."""
from pathlib import Path
import json,time,collections,statistics
D=Path(__file__).resolve().parent
load=lambda x:json.loads(x.read_bytes())
def snapshot():
    state=load(D/"current.json")
    order=load(D/"order.json")
    hist=list(map(json.loads,(D/"history.jsonl").read_text().splitlines()))
    summary=[]
    for task in order:
        fd=D/"tasks"/task
        if not(fd/"bank.json").exists():continue
        b=load(fd/"bank.json")
        rows=[load(r)for r in (fd/"episodes").glob("seed-*/result.json")]
        assert set(r["seed"]for r in rows)<=set(b["seeds"]) and len(rows)==len(set(r["seed"]for r in rows))
        assert all(r["sha256"]==b["sha256"] and r["language"]==b["by_seed"][str(r["seed"])]["text"]for r in rows)
        limits=sorted(set(r["limit"]for r in rows))
        seen=set(b["training_scene_overlap"])
        report=dict(name=task,bank_sha256=b["sha256"],bank_size=len(b["seeds"]),overlap=len(seen),
            distinct_text=len(set(x["text"]for x in b["by_seed"].values())),
            rejected=collections.Counter(x["status"]for x in b["rejected"]),done=len(rows),wins=sum(r["success"]for r in rows),limits=limits)
        if rows:
            report["distinct_seed_counts"]={k:dict(n=len(a),wins=sum(r["success"]for r in a))for k,a in (
                ("matched",[r for r in rows if r["seed"]in seen]),("additional",[r for r in rows if r["seed"]not in seen]))}
            report["median_seconds"]={k:round(statistics.median(r[k]for r in rows),2)for k in ["reset","execution","policy_wall"]}
            report["calls"]=sum(len(r["calls"])for r in rows)
            report["proposed_actions"]=report["calls"]*50
            report["executed_actions"]=sum(r["steps"]for r in rows)
        summary.append(report)
    active=D/"tasks"/state.get("task","")/state.get("wave","")
    traces=[f.read_text(errors="replace")for f in active.glob("*.log")]
    recent=[v for v in hist if v.get("wave")==state.get("wave")and "gpu"in v]
    stats={}
    if recent:
        stats=dict(count=len(recent),peak_gpu_mib=[max(v["gpu"][i][1]for v in recent)for i in (0,1)],
            min_host_available_gib=min(v["free_host_GiB"] for v in recent),min_fast_free_gib=min(v["free_data_GiB"]for v in recent),
            lane_restarts=sum(s.count('child exit') for s in traces),lane_completions=[s.count('done ')for s in traces])
    op=D.parent/"round181order"
    return dict(as_of=time.strftime("%F %T"),order=order,current=state,stats=stats,tasks=summary,
        active_pool=load(op/"next.json")["episodes"],order_collected=len(list((op/"frames").glob("*/pass.json"))))
if __name__=="__main__":print(json.dumps(snapshot(),ensure_ascii=False))
