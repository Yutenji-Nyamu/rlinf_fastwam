"""Summarize only the profiled process and the marked physics calls."""
from collections import Counter
import json
from pathlib import Path

def union(intervals):
    total=0.; end=-float("inf")
    for lo,hi in sorted(intervals):
        if hi>max(lo,end):total+=hi-max(lo,end)
        end=max(end,hi)
    return total

def summarize(root):
    jobs=root/"g5-repeat32/worker-eval-p1"
    remote=root/"g6-repeat32/worker-eval-p1"
    files={p.name:p.stat().st_size for p in remote.glob("*") if p.name in ("action.tracy","capture.log","tracy-port.json")}
    out={"tracy_files":files}
    log=remote/"capture.log"
    if log.is_file():out["tracy_log"]=log.read_text(errors="replace")[-600:]
    path=jobs/"action-trace.json"
    if not path.is_file():
        out["summary"]="No CUDA trace yet"
        return out
    events=json.loads(path.read_bytes())["traceEvents"]
    windows=[(x["ts"],x["ts"]+x["dur"]) for x in events if x.get("ph")=="X" and x.get("name")=="dojo/physics"]
    selected=[];copies=[];by_time=Counter();by_count=Counter();runtimes=Counter()
    for event in events:
        if event.get("ph")!="X" or "dur" not in event:continue
        name=event.get("name","");cat=event.get("cat","").lower()
        is_kernel=cat=="kernel"
        is_copy=cat in ("gpu_memcpy","gpu_memset")
        if not (is_kernel or is_copy or cat in ("cuda_runtime","cuda_driver")):continue
        start=event["ts"];finish=start+event["dur"]; total=0.
        for lo,hi in windows:
            clipped=(max(lo,start),min(hi,finish))
            if clipped[1]<=clipped[0]:continue
            total+=clipped[1]-clipped[0]
            if is_kernel:selected.append(clipped)
            if is_copy:copies.append(clipped)
        if total:
            if is_kernel:by_time[name]+=total;by_count[name]+=1
            elif not is_copy:runtimes[name]+=total
    wall=union(windows)
    out.update(steps=len(windows),wall_ms=wall/1000,kernel_union_ms=union(selected)/1000,
               copy_union_ms=union(copies)/1000,gpu_union_ms=union(selected+copies)/1000,
               clipped_kernel_events=sum(by_count.values()),categories=dict(Counter(x.get("cat","") for x in events if x.get("ph")=="X").most_common(12)),
               top_kernel_ms=[(k,v/1000,by_count[k]) for k,v in by_time.most_common(10)],
               top_api_ms=[(k,v/1000) for k,v in runtimes.most_common(10)])
    out["summary"]={k:out[k] for k in ("steps","wall_ms","gpu_union_ms","clipped_kernel_events")}
    return out
