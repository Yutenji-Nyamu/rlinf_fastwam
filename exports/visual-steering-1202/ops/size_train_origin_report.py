"""Summarize only scored native episodes from the frozen training-origin panel."""
from size_training_cohort192 import BANK, EVALUATION, NAME, verify
from size_official_cohort import read
import json


def scores(bank, directory):
    training=set(bank["training_scene_overlap"])
    counts=dict(training_scene=[0,0],extension_scene=[0,0])
    for seed in bank["seeds"]:
        result=directory/f"seed-{seed}/result.json"
        if not result.exists():
            continue
        row=read(result)
        if (row["seed"]!=seed or row["language_protocol"]!=bank["sha256"]
                or row["goal"]!=bank["by_seed"][str(seed)]["text"] or row["condition"]!="A"):
            raise ValueError(f"Unexpected result at {result}")
        group=counts["training_scene" if seed in training else "extension_scene"]
        group[0]+=int(row["native_success"])
        group[1]+=1
    return counts


if __name__=="__main__":
    bank=read(BANK)
    verify(bank)
    for directory in sorted(EVALUATION.glob(f"*-{NAME}/formal/A")):
        print(json.dumps({"model":directory.parents[1].name,**scores(bank,directory)}))
