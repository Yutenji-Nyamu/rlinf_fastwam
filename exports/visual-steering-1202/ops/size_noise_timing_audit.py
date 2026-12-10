"""Read completed baseline receipts to verify policy RNGs and paired GPU wave timing."""
from collections import Counter
import hashlib
import json
import statistics

from size_official_cohort import B, save
from size_training_cohort192 import BANK, EVALUATION, NAME


def main():
    bank=json.loads(BANK.read_bytes())
    folder=EVALUATION/("base-"+NAME)/"formal/A"
    matches,total=0,0
    counts=Counter()
    for seed in bank["seeds"]:
        episode=folder/f"seed-{seed}"
        complete=json.loads((episode/"result.json").read_bytes())
        chunks=[json.loads(line) for line in (episode/"chunks.jsonl").read_text().splitlines()]
        if len(chunks)!=complete["calls"]:raise ValueError(seed)
        for call,row in enumerate(chunks,1):
            key=f"blocks_ranking_size:{seed}:{call}"
            expected=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"big")%(2**63-1)
            matches+=int(row["noise_seed"]==expected)
            total+=1
        group="training_seeds" if seed in bank["training_scene_overlap"] else "extended_seeds"
        counts[group]+=1;counts[group+"_success"]+=int(complete["native_success"])
    if matches!=total:raise ValueError("Recorded noise seed differs")
    cards={}
    for file in sorted(folder.glob("wave-*.json")):
        wave=json.loads(file.read_bytes());cards.setdefault(wave["card"],[]).append(wave["seconds"])
    batches=[]
    for file in sorted(folder.glob("batches-g*.jsonl")):
        batches.extend(json.loads(line) for line in file.read_text().splitlines())
    sizes=[b["batch_size"] for b in batches]
    summary=dict(scenes=192,noise_matches=matches,policy_calls=total,successes=dict(counts),wave_seconds=cards,
                 batches=len(sizes),batch_median=statistics.median(sizes),batch_mean=statistics.mean(sizes),
                 policy_batch_seconds_median=statistics.median(b["seconds"] for b in batches))
    save(B/"public/size-noise-timing-dec10.json",summary)
    print(json.dumps(summary))


if __name__=="__main__":main()
