"""Observe original demonstration commands on unscreened resets, separately from formal scores."""
import sys,json
from collections import Counter
from pathlib import Path
import numpy as np
from cabinet_replay import review,Drawer,advance_world


def run(root,z,rows,screen):
    def read(path):return json.loads(path.read_bytes())
    pilots=[]
    for j in (0,24,49):
        meta=read(z/f"pilot-{j}/pilot.json")
        seed=meta["seeds"][0];d=z/f"speed-contact42/seed-{seed}"
        v=review(d,meta["by_seed"][str(seed)])
        assert v["steps"]==len(read(d/"slot-events.json")["contacts"]) and v["success"]
        pilots.append(v)
    results=[]
    for name in ("offbank","control","empty","drop","miss","offset"):
        for f in sorted(root.glob(name+"-*.json")):
            d=read(f);i=d["episode"]
            x=np.load(f.with_suffix(".npz"));s=x['state']
            act=Drawer(d["observed"]["{a}"],True)
            old=Drawer(act.arm,True)
            for row,bits in zip(s,x["contacts"],strict=True):
                t=int(row[0]);u,v,g,h=row[7:10],row[10:13],row[13],row[14]
                if act.arm=="right":u,v,g,h=v,u,h,g
                for router,contacts in ((act,bits),(old,None)):
                    advance_world(router,t,(row[1:4],row[4:7]),x['origin'],g,h,u,v,x['offset'],contacts)
            assert act.events==d["events"] and act.active==d["active"]
            assert len(s)==d["steps"]
            result=dict(episode=i,seed=d["seed"],variant=name,steps=len(s),win=d["win"],
                    matched_scene=d["observed"]==d["expected"],expected=d["expected"]["{A}"],observed=d["observed"]["{A}"],
                    reason=read(screen/f'{d["seed"]}.json')["status"],phase=act.active,
                    travel_mm=d["travel_mm"],pinch=d["pinch"],
                    last_gap_mm=np.round(1000*(s[-1,1:4]-s[-1,4:7]),1).tolist(),
                    events=act.events,previous_events=old.events,nominal=rows[i]["events"])
            results.append(result)
    extra=[r for r in results if r["variant"]=="offbank"]
    return dict(pilots=pilots,other_seeds=len(extra),other_success=sum(r["win"]for r in extra),
        same_object=sum(r["matched_scene"] for r in extra),other_actions=sum(r['steps']for r in extra),
        reasons=Counter(r["reason"]for r in extra),rows=results)

if __name__=="__main__":
    from cabinet_experiment import B,SCREEN
    q=B/"size-ranking-1207"
    d=run(q/"physical-replay",q/"cabinet-priority",json.loads((B/"public/cabinet-audit-1212.json").read_bytes())["rows"],SCREEN)
    print({k:v for k,v in d.items() if k not in ("rows","pilots")})
    assert d['other_seeds']==16 and len(d["rows"])==21
    Path(sys.argv[1]).write_text(json.dumps(d,indent=2)+"\n")
