"""Match recorded drawer trajectories to hand-offs, then perturb the same observations.

Usage: python cabinet_contact_audit.py /path/to/physical-replay [result.json]
"""
from pathlib import Path
import json,sys,numpy as np
from collections import Counter
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"inference"))
from cabinet_slots import Drawer,advance_world

def run(root):
    rows=json.loads((here.parent/'public/cabinet-audit-1212.json').read_bytes())['rows']
    results=[]
    faults=Counter()
    for f in sorted(root.glob("drawer-*.npz"),key=lambda f:int(f.stem.split("-")[1])):
        i=int(f.stem.split("-")[1]); r=rows[i]
        d=np.load(f);arm=str(d["arm"]);a=int(arm=="right")
        assert bool(d["success"]) and r["arm"]==arm
        s=d["state"].copy();m=d["mask"][:,[0,1],[a,1-a]]
        if a:s[:,[7,8,9,10,11,12,13,14]]=s[:,[10,11,12,7,8,9,14,13]]
        origin,rel=d["origin"],d["offset"]
        close,bar,pull=[k["step"]for k in r["events"]]
        ref=Drawer(arm,True)
        def step(router,row,bits):
            return advance_world(router,int(row[0]),(row[1:4],row[4:7]),origin,row[13],row[14],
                                 row[7:10],row[10:13],rel,bits)
        for row in s:step(ref,row,None)
        assert ref.events==r["events"]
        for marked in (False,True):
            router=Drawer(arm,marked)
            replans=[j for j,(row,bits)in enumerate(zip(s,m),1) if step(router,row,bits)]
            assert [e["kind"]for e in router.events]==["object_grip","handle_grip","drawer_open"]
            first,h,o=[e["step"]for e in router.events]
            assert h==bar and o==pull and 0<=first-close<=1
            assert replans==([first,h,o] if marked else [first,o])
        results.append(dict(episode=i,seed=r["seed"],actions=len(s),nominal=[close,bar,pull],
                            actual=[first,h,o],object_bits=int(m[close-1,0]),
                            steps_to_pinch=int(np.argmax(m[close-1:,0]==3)),
                            handle_bits=int(m[bar-1,1]),travel_mm=round(float(origin[1]-s[pull-1,5])*1000,2)))
        def test(key,ok):
            assert ok,(i,key)
            faults[key]+=1
        # Counterfactual unit tests. Only recorded signals are varied, no claim of a physical rollout.
        r0=Drawer(arm,True)
        for row in s[close-1:bar]:step(r0,row,(0,0))
        test("near_object_closed_empty",r0.active=="grasp" and not r0.events)
        step(r0,s[first-1],(2,0))
        for row in s[bar-1:bar+3]:step(r0,row,(2,3))
        test("one_finger_at_pull",r0.active=="grasp" and r0.events[-1]["kind"]=="lost_object")
        r0=Drawer(arm,True)
        step(r0,s[first-1],(3,0))
        for j in range(3):step(r0,s[bar-1],(0,3))
        step(r0,s[bar-1],(3,0))
        test("brief_contact_loss",r0.active=="open" and r0.contact_y is None)
        step(r0,s[bar-1],(3,1))
        test("near_handle_no_pinch",r0.contact_y is None)
        step(r0,s[bar-1],(3,3))
        test("handle_confirmed",r0.contact_y is not None)
        # The hand reaches its target but the drawer stays closed or travels only 11 cm.
        short=s[pull-1].copy(); short[5]=origin[1]-.11
        step(r0,short,(3,3))
        test("partial_pull",r0.active=="open")
        short[5]=origin[1];step(r0,short,(3,0))
        test("handle_slip",r0.active=="open" and r0.contact_y is None)
        step(r0,s[bar-1],(3,3));step(r0,s[pull-1],(3,3))
        step(r0,s[bar-1],(3,3))
        test("closed_again",r0.active=="open")
        for j in range(4):step(r0,s[bar-1],(0,3))
        test("drop_with_closed_fingers",r0.active=="grasp")
        step(r0,s[pull-1],(3,3))
        test("regrasp_after_open",r0.active=="place")
        for j in range(5):step(r0,s[-1],(0,0))
        test("release_inside",r0.active=="place" and r0.released)
    assert len(results)>0
    return dict(replays=len(results),actions=sum(r["actions"] for r in results),
                matching_events=sum(sum(a==b for a,b in zip(r["nominal"],r["actual"]))for r in results),
                synthetic_checks=dict(faults),rows=results)

if __name__=="__main__":
    report=run(Path(sys.argv[1]))
    if len(sys.argv)>2:Path(sys.argv[2]).write_text(json.dumps(report,indent=2)+"\n")
    print({k:v for k,v in report.items() if k!="rows"})
