"""Export only numeric Direct results from the original run roots."""
import json
from pathlib import Path
from statistics import median
import sys,re

def read(path):
    return json.loads(path.read_bytes())

def audit(*roots):
    result = {}
    for root in roots:
        for directory in Path(root).iterdir():
            summaries = sorted(directory.glob("summary-endpoint-s*.json"))
            if not summaries:
                continue
            stage = directory / "endpoint"
            resolved = read(stage / "resolved.json")
            cfg = resolved["config"]
            points = {}
            for summary in summaries + sorted(directory.glob("summary-raw-n*.json")):
                doc = read(summary)
                assert doc.get("complete", True)
                assert doc["episodes"] == doc.get("requested", doc["episodes"])
                points[summary.stem[8:]] = [doc["successes"], doc["episodes"]]
            metrics = [json.loads(line) for line in (stage / "metrics-rank0.jsonl").open() if line.strip()]
            name=re.sub(r'(?<=-)sz[0-9]+-', '', directory.name)
            assert name not in result
            result[name] = dict(
                settings={k: cfg[k] for k in ("teacher_steps", "batch_size", "microbatch_per_rank",
                        "loss_action_dim", "warmup_steps", "lr", "betas", "weight_decay", "clip_grad")},
                trainable=resolved["mutable_parameters"], windows=resolved["windows"],
                evaluations=points,
                train_rank0=dict(median_seconds=round(median(x["seconds_per_update"] for x in metrics),4),
                       peak_allocated_GiB=round(max(x["peak_gib"] for x in metrics),2),
                       first_and_last_mse=[metrics[i]["endpoint_mse"] for i in (0,-1)]))
    return result

if __name__ == "__main__":
    print(json.dumps(audit(*sys.argv[1:]),sort_keys=True,indent=2))
