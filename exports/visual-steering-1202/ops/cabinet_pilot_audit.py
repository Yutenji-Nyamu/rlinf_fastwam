"""Validate matched trajectories and stress phase logic without changing official scores."""
import json,sys
from pathlib import Path
import numpy as np
from cabinet_experiment import B,SCREEN,read,save
from cabinet_replay import review,lines
from cabinet_slots import Drawer,advance_world
WORK=B/"size-ranking-1207/cabinet-priority"

def check_faults():
    obj=np.array([-.1,0.,.76]);origin=np.array([.1,.1,.75]);rel=np.array([0.,-.04,.04])
    grip=origin+rel
    r=Drawer("left",True)
    def step(t,g,h,tip,other,travel=0):
        return advance_world(r,t,(obj,origin-[0,travel,0]),origin,g,h,tip,other,rel)
    assert not step(1,.1,1.,obj+.12,grip) and r.active=="grasp"
    assert step(2,.1,1.,obj,grip) and r.active=="open"
    assert not step(3,.1,.1,obj,grip+.15)
    assert step(4,.1,.1,obj,grip)
    assert step(5,.1,.1,obj,grip-[0,.15,0])
    assert r.active=="open" and r.contact_y is None
    assert step(6,.1,1.,obj,grip-[0,.15,0],.15)
    assert step(7,.1,1.,obj,grip,.01) and r.active=="open"
    for t in range(8,12):step(t,1.,0.,obj+.1,grip,.15)
    assert r.active=="grasp"
    assert step(12,.2,1.,obj,grip,.15) and r.active=="place"
    return ["missed_object","missed_handle","no_drawer_motion","closed_again","dropped_object","regrasp_with_open_drawer"]

def run():
    trials=[read(WORK/f"speed-{mode}/trace.json") for mode in ("native","cpu")]
    native,cpu=trials
    assert native["rows"]==cpu["rows"] and not cpu["planner"]["fallbacks"] and cpu["planner"]["calls"]>0
    import PIL.Image as Image
    results=[];shots=[]
    for i in (0,24,49):
        meta=read(WORK/f"pilot-{i}/result.json")
        seed=meta["seed"]
        folder=WORK/f"speed-native/seed-{seed}"
        row=review(folder,read(SCREEN/f"{seed}.json"))
        assert row["success"] and row["events"]==meta["events"]
        chunks=lines(folder/"chunks.jsonl")
        groups={}
        for c in chunks:
            mark=c["guidance"]["event_points"]
            if not mark:continue
            key=(c["route"][0],mark[0]["kind"])
            groups.setdefault(key,c["start"])
        assert len(groups)==4
        for start in groups.values():
            with np.load(folder/f"input-{start:04}.npz") as f:
                image=f['model_head']
                if image.shape[0]==3:image=image.transpose(1,2,0)
                shots.append(Image.fromarray(image.astype('uint8')).resize((320,240)))
        results.append(row)
    preview=Image.new("RGB",(1280,720))
    for i,s in enumerate(shots):preview.paste(s,(i%4*320,i//4*240))
    preview.save(B/"public/cabinet-pilot-preview.jpg",quality=91)
    report=dict(tests=check_faults(),cases=results,comparison=trials,
                relative_gain=1-cpu["seconds"]/native["seconds"])
    save(B/"public/cabinet-tests-1212.json",report)
    print([r["steps"]for r in results],report["relative_gain"],report["tests"])
if __name__=="__main__":run()
