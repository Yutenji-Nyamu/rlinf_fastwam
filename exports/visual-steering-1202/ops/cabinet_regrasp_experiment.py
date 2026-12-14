"""Run one new guide after the cabinet task prompt, then return to the original phases."""
from pathlib import Path
import hashlib
import argparse
import json
import numpy as np

import cabinet_stages as cs
import size_experiment_queue as q
from cabinet_experiment import read, save, BANK, TASK
from cabinet_regrasp_teacher import BASE, WORK
from cabinet_regrasp_slots import RecoveryRoute


def replay(seed,root,weight,bank):
    folder=root/f"seed-{seed}"
    ctx=read(folder/"initial.json")
    outcome=read(folder/"result.json")
    assert seed==ctx["seed"]==outcome["seed"] and ctx["limit"]==700
    assert outcome["language_protocol"]==bank["sha256"] and ctx["checkpoint"]==str(weight)
    assert ctx["goal"]==bank["by_seed"][str(seed)]["text"]
    log=read(folder/"slot-events.json")
    router=RecoveryRoute(*ctx["xyz"])
    chunks=[json.loads(line) for line in (folder/"chunks.jsonl").read_bytes().splitlines()]
    with np.load(folder/"scorer.npz") as f:traj=f["step_xyz_tcp_grip_qpos"]
    n=0
    for j,chunk in enumerate(chunks,1):
        assert chunk["start"]==n and chunk["route"]==router.keys() and chunk["instruction"]==ctx["goal"]
        noise=int.from_bytes(hashlib.sha256(f"{TASK}:{seed}:{j}".encode()).digest()[:8],"big")%(2**63-1)
        assert chunk["noise_seed"]==noise and n<chunk["end"]<=n+50
        for i in range(n,chunk["end"]):
            row=traj[i]
            both=bool(i<len(log["contacts"]) and log["contacts"][i][0]==3)
            change=router.observe(i+1,row[1:4],row[4:7],row[7:10],row[13],both)
            assert not change or i+1==chunk["end"]
        n=chunk["end"]
        assert n==len(traj) or change or n-chunk["start"]==50
    assert n==len(traj) and router.events==log["events"]
    old=read(BASE/f"seed-{seed}"/"result.json")
    used=any(c["route"]==["regrasp","task"] for c in chunks)
    return dict(seed=seed,before=bool(old["native_success"]),after=bool(outcome["native_success"]),
                used=used,events=router.events,steps=n)


def evaluate(role,ckpt,parent,bank,seeds,run=WORK,tag="regrasp"):
    weight=cs.FAST/f"{tag}-{role}"
    tables=dict(task=dict(checkpoint=str(parent),table="task"),
                regrasp=dict(checkpoint=str(ckpt),table="guide"))
    spec=dict(base_model=str(q.BASE),tables=tables,scheduler="cabinet-regrasp-v1")
    path=weight/"size_slots.json"
    if path.exists() and read(path)!=spec:raise ValueError("Bank already selected")
    save(path,spec)
    key=f"cabinet-{tag}-{role}"+q.CABINET_PROTOCOL
    summary=q.evaluate(key,weight,"A","formal")
    out=q.EVALUATION/key/"formal/A"
    cases=[replay(seed,out,weight,bank) for seed in bank["seeds"]]
    assert len(cases)==summary["n"]==192 and sum(c["after"] for c in cases)==summary["success"]
    def counts(rows):
        return dict(total=len(rows),success=sum(c["after"] for c in rows),used=sum(c["used"] for c in rows),
                    gained=[c["seed"] for c in rows if not c["before"] and c["after"]],
                    lost=[c["seed"] for c in rows if c["before"] and not c["after"]])
    receipt=dict(role=role,checkpoint=str(ckpt),protocol=bank["sha256"],all=counts(cases),
                 recovery_sources=counts([c for c in cases if c["seed"] in seeds]),
                 remainder=counts([c for c in cases if c["seed"] not in seeds]),cases=cases)
    save(run/f"results-{role}.json",receipt)
    return receipt["all"]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--continue-50k",action="store_true")
    extend=parser.parse_args().continue_50k
    run,tag=WORK,"regrasp"
    if extend:
        run,tag=WORK/"extend-50k","regrasp50k"
        assert (WORK/"complete.json").is_file()
        # This entry point runs in its own process. Other phases stay at 30k.
        cs.STEPS[2]=50000
    parent=Path(read(WORK.parent/"slot1-selected.json")["parents"]["task"])
    assert parent.name=="global_step_50000" and read(BASE/"summary.json")["success"]==173
    seeds={int(r["scene"].split("-")[1]) for r in read(WORK/"manifest.json")["recovery"]}
    assert seeds and set(read(WORK/"start.json")["seeds"])==seeds
    checkpoints=cs.train(2,"regrasp",parent)
    bank=read(BANK)
    results={role:evaluate(role,checkpoints[role],parent,bank,seeds,run,tag) for role in cs.ORDER}
    resume=read(run/"request.json")["return_to"] if extend else read(WORK/"paused.json")["ckpt"]
    save(run/"complete.json",dict(results=results,return_to=str(resume)))


if __name__=="__main__":main()
