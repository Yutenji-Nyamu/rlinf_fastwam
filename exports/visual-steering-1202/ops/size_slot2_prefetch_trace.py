"""Reproduce the dual-slot timing table from a finished --prefetch-trial.

Private trace paths, input tensors and Python stacks remain in the experiment directory.
"""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import median, mean
from size_slot2_memory_trace import split
from size_slot2_forward_trace import summarize
from size_sort_training_trace import analyze
from size_slot2_fused_profile import phase_summary


def by_shape(path):
    """Find large work by actual launch, separating forward replay from the derivative."""
    with gzip.open(path, "rt") as f:
        events = json.load(f)["traceEvents"]
    spans = [e for e in events if e.get("cat") in ("cpu_op", "user_annotation") and "dur" in e]
    back = [e for e in spans if e["name"].startswith("autograd::engine::evaluate_function")]
    start = min(e["ts"] for e in back)
    end = max(e["ts"] + e["dur"] for e in back)
    lineage = defaultdict(list)
    lookup = {}
    for e in sorted(spans,key=lambda ev:(ev['ts'],-ev['dur'])):
        stack = lineage[e["tid"]]
        while stack and stack[-1]["ts"] + stack[-1]["dur"] < e["ts"] + e["dur"] - .01:
            stack.pop()
        stack.append(e)
        args = e.get("args", {})
        owner = next((s["name"].rsplit(": ",1)[-1] for s in reversed(stack)
                      if s["name"].startswith("autograd::engine::evaluate_function")), "")
        module = next((s["name"].split("/")[-1] for s in reversed(stack)
                       if s["name"].startswith("slot37/")), "")
        dims = args.get("Input Dims", [])
        types = args.get("Input type", [])
        phase = "forward" if e["ts"] < start else "backward" if e["ts"] <= end else "after"
        if "External id" in args:
            lookup[args["External id"]] = (phase, owner, module, e["name"], dims, types)
    rows = defaultdict(Counter)
    counts = Counter()
    for ev in events:
        if ev.get("ph") != "X" or ev.get("cat") not in ("kernel","gpu_memcpy","gpu_memset"):
            continue
        launch = lookup.get(ev.get("args",{}).get("External id"))
        if not launch:
            continue
        phase, owner, module, op, dims, types = launch
        if phase == "after" or "nccl" in ev["name"].lower():
            continue
        if op in ("aten::mm","aten::addmm") and phase=="backward":
            tag = "recompute" if module else "derivative"
        else:
            tag = owner if phase=="backward" else module
        key = (op,tag,str(dims)[:110],str(types[:2])[:56])
        rows[phase][key] += ev["dur"]
        counts[phase,key] += 1
    return {phase:[dict(op=k[0],context=k[1],dims=k[2],types=k[3],ms=round(us/1000,3),
                        calls=counts[phase,k]) for k,us in c.most_common(28)]
            for phase,c in rows.items()}


def collect(root):
    def read(p):
        return json.loads(p.read_bytes())
    results = read(root/'results.json')
    control = [results[k]['median_s'] for k in ('control','control-repeat','control-end')]
    ref = mean(control)
    for name,r in results.items():
        r['saved_percent'] = round((1.0-r['median_s']/ref)*100,3)
        for i in (0,1):
            info = read(root/name/f'rank-{i}.json')
            r.setdefault('reserved_gib',[]).append(round(info['reserved_bytes']/2**30,3))
            r.setdefault('losses',[]).append(info['checked_losses'])
    report = dict(task='blocks_ranking_size',stage='slot2-large-256-adamw',checkpoint=30000,
                  profile_mode='fuse-score+cast+norm+ordered',batch=32,micro_per_gpu=16,
                  warmup=3,timed_updates=8,checked_updates=2,
                  control_median_mean_s=ref,cases=results,
                  probability_mismatches_fp32_bf16=read(root/'probability-check.json'),
                  ranks=[])
    for idx in (0,1):
        path = root/f'forward-rank-{idx}.json.gz'
        report['ranks'].append(dict(forward=summarize(path),backward=analyze(path),
                                    origins=split(path),device=phase_summary(path),shapes=by_shape(path)))
    return report


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("cases",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    data = collect(args.cases)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
