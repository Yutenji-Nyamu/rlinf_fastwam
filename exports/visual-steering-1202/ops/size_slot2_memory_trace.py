"""Sum only kernel costs at their launch origin. Count copies and tagged forward replay."""
from collections import Counter, defaultdict
import gzip
import json


def split(path):
    with gzip.open(path, "rt") as f:
        events = json.load(f)["traceEvents"]
    host = [e for e in events if e.get("cat") in ("cpu_op", "user_annotation") and "dur" in e]
    engine = [e for e in host if e["name"].startswith("autograd::engine::evaluate_function")]
    start = min(e["ts"] for e in engine)
    end = max(e["ts"] + e["dur"] for e in engine)
    pending = defaultdict(list)
    origin = {}
    for e in sorted(host, key=lambda v:(v["ts"], -v["dur"])):
        stack = pending[e["tid"]]
        while stack and stack[-1]["ts"] + stack[-1]["dur"] < e["ts"] + e["dur"] - .01:
            stack.pop()
        stack.append(e)
        labels = [a["name"][7:] for a in stack if a["name"].startswith("slot37/")]
        phase = "forward" if e["ts"] < start else "backward" if e["ts"] <= end else "update"
        key = e.get("args",{}).get("External id")
        if key is not None:
            origin[key] = (phase, labels[-1] if labels else "", e["name"])
    weights = defaultdict(Counter)
    replay = defaultdict(Counter)
    transfers = Counter()
    counts = Counter()
    for e in events:
        if e.get("ph") != "X" or e.get("cat") not in ("kernel","gpu_memcpy","gpu_memset"):
            continue
        args = e.get("args",{})
        phase, label, op = origin.get(args.get("External id"), ("other","","unattributed"))
        name = e["name"].lower()
        if e["cat"] == "gpu_memcpy":
            for direction in ("htod", "dtoh", "dtod"):
                if direction in name:
                    transfers[direction+"_bytes"] += args.get("bytes",0)
                    transfers[direction+"_us"] += e["dur"]
                    counts[direction] += 1
        if op in ("aten::mm","aten::addmm"):
            if label:
                replay[phase][label] += e["dur"]
            weights[phase]["linear_tagged" if label else "linear_untagged"] += e["dur"]
        else:
            if "nccl" in name:
                op = "nccl"
            elif op == "unattributed" and e["name"].startswith("_"):
                op = e["name"].split("(")[0][:60]
            weights[phase][op] += e["dur"]
    def ordered(c):
        return {k:round(v/1000,3) for k,v in c.most_common(22)}
    return dict(operators_ms={k:ordered(v) for k,v in weights.items()},
                # Linear layers tagged on their forward call. During backward
                # these tags occur only when a checkpoint region is re-entered.
                tagged_linear_ms={k:ordered(v) for k,v in replay.items()},
                transfers=dict(transfers), transfer_calls=dict(counts))
