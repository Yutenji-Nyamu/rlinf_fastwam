"""Replay the opt-in router on saved SAM observations; native XYZ only scores decisions afterwards."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from size_runtime import B,OUT
sys.path.insert(0, str(B/"inference"))
from size_slot_routes import OBJECTS, VisualSlotSchedule, official_slot

ARMS=("left","right")
NAMES=("large","middle","small")


def main():
    bank=json.loads((OUT/"evaluation96/seeds-formal.json").read_bytes())["seeds"]
    root=OUT/"evaluation96/base/formal/B"
    all_events, per_scene = [], []
    for seed in bank:
        source=root/f"seed-{seed}"
        init=json.loads((source/"initial.json").read_bytes())
        target=json.loads((source/"result.json").read_bytes())
        rows=np.load(source/"scorer.npz")["step_xyz_tcp_grip_qpos"]
        trace={r["step"]:r for r in map(json.loads,(source/"monitor.jsonl").read_text().splitlines())}
        slots=VisualSlotSchedule()
        grip={arm:float(init["initial_qpos"][i]) for arm,i in zip(ARMS,(6,13))}
        if 0 in trace:
            e=trace[0]
            slots.visual_step(0,e["blocks"],e["monitor"]["evidence"]["held"],grip)
        case=[]
        audit = {}
        for row in rows:
            t=int(row[0])
            next_grip=dict(zip(ARMS,row[16:18]))
            slots.gripper_step(t,grip,next_grip,dict(zip(ARMS,(row[10:13],row[13:16]))))
            grip=next_grip
            if t not in trace:
                continue
            e=trace[t]
            name=slots.active
            if slots.visual_step(t,e["blocks"],e["monitor"]["evidence"]["held"],grip):
                idx=NAMES.index(name)
                pos=row[1+3*idx:4+3*idx]
                init_z=init["xyz"][idx][2]
                before=rows[max(t-6,0),1+3*idx:4+3*idx]
                correct=bool(official_slot(name,pos) and abs(pos[2]-init_z)<=.018 and
                             np.linalg.norm(pos-before)<=.015)
                case.append(dict(seed=seed,object=name,evidence_step=slots.last_confirmation[0],evidence=slots.last_confirmation[1],advanced=t,
                                 native_supported_at_slot=correct))
        if slots.active is not None and len(case)<2 and target["native_success"]:
            name = slots.active
            col = 1+3*NAMES.index(name)
            pos = rows[-1,col:col+3]
            if not official_slot(name,pos):
                cause = "native_success_at_another_position"
            elif name not in slots.initial_z:
                cause = "reset_identity_unavailable"
            elif slots.pending is None:
                cause = "no_associated_release"
            else:
                cause = "placement_not_confirmed_twice"
            audit = dict(next_object=name,reason=cause)
        all_events.extend(case)
        per_scene.append(dict(seed=seed,native_success=target["native_success"],switched=len(case),events=case,audit=audit))
    native_success=[r for r in per_scene if r["native_success"]]
    result=dict(source="recorded B96, SAM cadence 25; original actions and observations",
                scenes=len(per_scene),switches=len(all_events),verified=sum(r["native_supported_at_slot"] for r in all_events),
                distinct_scenes=sum(r["switched"]>0 for r in per_scene),completed_routes=sum(r["switched"]==3 for r in per_scene),
                native_successes=len(native_success),successful_scenes_switch_counts=dict(Counter(r["switched"] for r in native_success)),
                missing_first_two_diagnosis=dict(Counter(r["audit"]["reason"] for r in per_scene if r["audit"])),
                cases=per_scene)
    (OUT/"size-slots-replay96.json").write_text(json.dumps(result,indent=2))
    print({k:v for k,v in result.items() if k!="cases"})


if __name__=="__main__":
    main()
