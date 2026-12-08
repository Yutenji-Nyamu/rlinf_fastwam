"""Combine synchronous two-rank timing and numerical checks from a paired prompt trial."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from statistics import median, quantiles


def summarize(folder):
    ranks = [json.loads((folder / f"rank-{rank}.json").read_bytes()) for rank in (0, 1)]
    if len(ranks[0]) != len(ranks[1]) or len(ranks[0]) not in (4, 6):
        raise ValueError("Waiting for both passes on both ranks")
    modes = {}
    for left, right in zip(*ranks):
        if left["retained"] != right["retained"]:
            raise ValueError("Layer selection differs between ranks")
        mode = len(left["retained"])
        row = modes.setdefault(mode, dict(layers=left["retained"], passes=[], max_allocated_gib=0.,
                                          max_reserved_gib=0., max_loss_difference=0., max_gradient_difference=0.,
                                          max_adam_prompt_difference=0., gradient_elements=[], nonzero_gradient_elements=[]))
        if len(left["seconds"]) != 10 or len(right["seconds"]) != 10:
            raise ValueError("Expected ten timed updates per pass and rank")
        times = [max(pair) for pair in zip(left["seconds"], right["seconds"])]
        row["passes"].append(dict(median_s=median(times), seconds=times))
        for measured in (left, right):
            for field in ("allocated", "reserved"):
                key = f"max_{field}_gib"
                row[key] = max(row[key], measured[field+"_bytes"] / 2**30)
        for pair in zip(left["comparisons"], right["comparisons"]):
            if len(pair) != 2 or pair[0]["step"]!=pair[1]["step"]:
                raise ValueError("Numerical checks refer to different steps")
            row["gradient_elements"].append(sum(x["gradient"]["elements"] for x in pair))
            row["nonzero_gradient_elements"].append(sum(x["gradient"]["nonzero"] for x in pair))
            for record in pair:
                row["max_loss_difference"]=max(row["max_loss_difference"],record["loss_abs"])
                row["max_gradient_difference"]=max(row["max_gradient_difference"],record["gradient"]["max_abs"])
                row["max_adam_prompt_difference"]=max(row["max_adam_prompt_difference"],record["updated_prompt"]["max_abs"])
    for row in modes.values():
        if len(row["passes"]) != 2 or set(row["gradient_elements"])!={98304} or min(row["nonzero_gradient_elements"])==0:
            raise ValueError("Expected two passes covering both 32-row prompt tables")
        values = sum((p["seconds"] for p in row["passes"]), [])
        q1,_,q3=quantiles(values,n=4,method="inclusive")
        row.update(median_s=median(values), q1_s=q1, q3_s=q3, timed_steps=len(values))
    for row in modes.values():
        row["time_saved_percent"] = 100*(1-row["median_s"]/modes[0]["median_s"])
    return dict(time=datetime.now().astimezone().isoformat(timespec="seconds"), run=folder.name,
                checkpoint_step=5000, prompt_rows_per_tower=32, global_batch=32, gpus=[5,6],
                timing="slower rank per synchronized update; two reversed passes, ten timed steps per pass",
                numerical_comparison="first two updates per pass with identical batches, initial optimizer, flow times and noise",
                modes=modes)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=summarize(args.folder)
    args.output.write_text(json.dumps(result,indent=2))
    for n,row in result["modes"].items():
        print(n, row["median_s"], row["time_saved_percent"], row["max_allocated_gib"],
              row["max_loss_difference"],row["max_gradient_difference"],row["max_adam_prompt_difference"])
