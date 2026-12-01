"""Audit distinct native training layouts, and compare early and late visits to the same layout."""
from bisect import bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean
import sys


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.endswith("}")]


def window(groups):
    visits = defaultdict(list)
    for _, idx, episodes in groups:
        visits[idx].extend(episodes)
    return visits


def main():
    formal = Path.home() / "deployment-20261130/bottle-stage256-56"
    plan = json.loads((formal/"plan.json").read_text())
    cfg = json.loads((formal/"native-g5.json").read_text())
    sys.path.insert(0, str(Path(plan["training_source"])/"rlinf/envs/robodojo"))
    from protocol import layout_pools
    pool = layout_pools(cfg["layout_root"], plan["task"])["train"]
    groups = []
    skipped = Counter()
    changed = 0
    for gpu in (5, 6):
        for box in sorted(formal.glob(f"native-g{gpu}-p[0-3]")):
            resets = lines(box/"requested-layouts.jsonl")
            times = [r["time"] for r in resets]
            invalid = box/"invalid-resets.jsonl"
            if invalid.is_file():
                changed += sum(r.get("mode")=="train" for r in lines(invalid))
            for wave in lines(box/"completed-waves.jsonl"):
                if wave["mode"] != "train":
                    continue
                i = bisect_right(times,wave["time"])-1
                if i<0 or resets[i]["mode"]!="train":
                    skipped["no_matching_request"] += 1
                    continue
                ids = resets[i]["requested"]
                rows = wave["rows"]
                if len(ids)!=len(rows) or any(pool[idx]["source_layout_id"]!=r["layout"] for idx,r in zip(ids, rows)):
                    skipped["source_id_mismatch"] += 1
                    continue
                for start in range(0,len(rows),8):
                    batch_ids=ids[start:start+8]
                    if len(batch_ids)!=8 or len(set(batch_ids))!=1:
                        raise ValueError("Malformed GRPO layout group")
                    groups.append((wave["time"],batch_ids[0],rows[start:start+8]))
    groups.sort(key=lambda item:item[0])
    visits=window(groups)
    counts=Counter(idx for _,idx,_ in groups)
    first,last=window(groups[:320]),window(groups[-320:])
    summary={}
    for minimum in (1,2):
        common=sorted(k for k in first.keys()&last.keys() if min(len(first[k]),len(last[k]))>=8*minimum)
        def score(records,field):
            return mean(mean(row[field] for row in records[k]) for k in common)
        summary[minimum]=dict(layouts=len(common),first_success=score(first,"success"),last_success=score(last,"success"),
                              first_bottles=score(first,"bottles"),last_bottles=score(last,"bottles"))
    by_seed=Counter(pool[idx]["layout_seed"] for idx in counts)
    available=Counter(row["layout_seed"] for row in pool)
    print(json.dumps(dict(group_count=len(groups),episodes=sum(len(r) for _,_,r in groups),
         distinct_layouts=len(visits),max_layout_id=max(visits),pool=len(pool),
         distinct_by_seed=by_seed,available_by_seed=available,min_visited=min(counts.values()),max_visited=max(counts.values()),
         reported_source_numbers=len({pool[idx]["source_layout_id"] for idx in visits}),
         unmatched_completed_waves=skipped,recorded_train_invalid_resets=changed,
         common_layout_mean_first_last_320_groups=summary)))


if __name__=="__main__":
    main()

