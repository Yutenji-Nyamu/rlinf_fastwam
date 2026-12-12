"""Score three immutable sorting banks with deferred switches, paired to their original results."""
from collections import Counter
from pathlib import Path
import sys
import size_experiment_queue as q
from size_eval192_weights import HOT,checksum
from size_eval192_queue import check_episode

sys.path.insert(0,str(q.B/"inference"))
from sort_cut_history import audit

ROOT = q.STATE/"slot2-at-boundary"
REQUEST = ROOT/"request.json"
ROLES = ("final","best","early")


def plan():
    bank=q.read(q.instruction_file("base"+q.EXPANDED_PROTOCOL))
    assert len(set(bank["seeds"]))==len(bank["seeds"])==192
    rows=[]
    for role in ROLES:
        model=HOT/("slot2-privileged-"+role)
        original=model.name+q.EXPANDED_PROTOCOL
        stats=q.read(q.EVALUATION/original/"formal/A/summary.json")
        assert stats["n"]==192 and Path(stats["checkpoint"])==model and stats["language_protocol"]==bank["sha256"]
        spec=q.read(model/"size_slots.json")
        assert spec["scheduler"]=="privileged-placement-v2" and Path(spec["base_model"])==q.BASE
        tables={name:checksum(Path(value["checkpoint"])/"size_prompt.pt") for name,value in spec["tables"].items()}
        assert set(tables)=={"task","subtask_small","subtask_middle","subtask_large"}
        rows.append(dict(role=role,model=str(model),original=original,original_success=stats["success"],
                         steps=spec["steps"],tables=tables,bank_sha256=checksum(model/"size_slots.json"),
                         label="slot2-at-boundary-"+role+q.EXPANDED_PROTOCOL))
    return dict(task="blocks_ranking_size",condition="A",n=192,panels=rows,
                after="cabinet",before="sorting-slot3-resume",protocol=bank["sha256"],trigger="chunk_end")


def register():
    request=plan()
    if REQUEST.exists() and q.read(REQUEST)!=request:
        raise RuntimeError("A different routing comparison is already registered")
    ROOT.mkdir(exist_ok=True)
    q.save(REQUEST,request)
    print([(p["role"],p["original_success"],p["steps"]) for p in request["panels"]])


def run():
    request=q.read(REQUEST)
    if request!=plan(): raise ValueError("The pair list or checkpoint bytes changed")
    bank=q.read(q.instruction_file("base"+q.EXPANDED_PROTOCOL))
    results=[]
    for row in request["panels"]:
        label=row["label"]
        model=Path(row["model"])
        result=q.evaluate(label,model,"A","formal")
        assert result["n"]==192 and result["language_protocol"]==bank["sha256"]
        a=q.EVALUATION/row["original"]/"formal/A"
        b=q.EVALUATION/label/"formal/A"
        pairs=Counter()
        rows=[]
        for seed in bank["seeds"]:
            entry=bank["by_seed"][str(seed)]
            hit1,hit2=[check_episode(d/f"seed-{seed}",seed,entry,bank["sha256"],model) for d in (a,b)]
            key=("both" if hit1 else "only_boundary") if hit2 else ("only_immediate" if hit1 else "neither")
            pairs[key]+=1
            item=audit(b,seed,deferred=True)
            rows.append(dict(seed=seed,pair=key,steps=item["length"],requests=item["calls"]))
        assert pairs["both"]+pairs["only_immediate"]==row["original_success"]
        assert pairs["both"]+pairs["only_boundary"]==result["success"]
        results.append(dict(role=row["role"],wins=result["success"],previous=row["original_success"],
                     delta=result["success"]-row["original_success"],paired=dict(pairs),n=192))
        q.save(ROOT/(row["role"]+".json"),dict(summary=results[-1],rows=rows))
        q.save(ROOT/"progress.json",results)
    q.save(ROOT/"complete.json",dict(results=results,protocol=bank["sha256"]))


if __name__=="__main__":
    if sys.argv[1:]==["--register"]: register()
    elif not sys.argv[1:]: run()
    else: raise SystemExit("Expected --register or no argument")
