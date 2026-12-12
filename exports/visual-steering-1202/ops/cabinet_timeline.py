"""Export the 50 hand-offs and six real motion traces for the local timeline."""
import sys,json
from pathlib import Path
import numpy as np
from cabinet_experiment import B,read,LANG,SCREEN

def export(root,public):
    cases=[]
    for name in ("control-0","empty-0","drop-0","miss-0","offset-0","offbank-43"):
        d=read(root/(name+'.json'));x=np.load(root/(name+'.npz'))
        s=x['state'];c=x['contacts']
        drawer=np.round(1000*(x['origin'][1]-s[:,5]),2)
        obj=np.linalg.norm(s[:,1:4]-s[:,7:10],axis=1)
        offset=np.round(1000*(s[:,1:3]-s[:,4:6]),2)
        cases.append(dict(mode=name.split("-")[0],events=d['events'],count=len(s),win=d['win'],pins=c.tolist(),
                       drawer_mm=drawer.tolist(),tip_mm=np.round(1000*obj,1).tolist(),
                       xy_mm=offset.tolist(),opening=np.round(s[:,13:15],2).tolist()))
    pilot=read(public/"cabinet-physical-1212.json")
    extra=read(public/"cabinet-extras-1212.json")
    by_id={r["episode"]:r for r in extra["rows"]if r["variant"]=="offbank"}
    rows={r["episode"]:r for r in pilot['rows']}
    result=[]
    for e in read(LANG):
        j=e["episode"]
        if j in rows:
            f=rows[j]
            scene=read(SCREEN/f"{e['seed']}.json")["episode_info"]
            f.update(win=True,screened=True,expected=e["params"]["{A}"],observed=scene["{A}"])
        else:
            data=by_id[j]
            assert set(x["{a}"] for x in [e["params"],read(root/f"offbank-{j}.json")["observed"]])=={"left"}
            x=np.load(root/f'offbank-{j}.npz')
            u,v,w=[k["step"]for k in data["events"][:3]]
            assert [k["kind"]for k in data["events"][:3]]==["object_grip","handle_grip","drawer_open"]
            g,b,o=[k["step"]for k in data["nominal"]]
            mask=x["contacts"][g-1:,0]==3
            f=dict(episode=j,seed=e["seed"],actions=data["steps"],win=data["win"],screened=False,
                   expected=data["expected"],observed=data["observed"],nominal=[g,b,o],actual=[u,v,w],
                   object_bits=int(x["contacts"][g-1,0]),steps_to_pinch=int(np.argmax(mask))if mask.any()else None,
                   travel_mm=round(float(x["origin"][1]-x["state"][w-1,5])*1000,2))
        assert f["expected"].split("/")[0]==f["observed"].split("/")[0]
        result.append(f)
    assert len(result)==len(set(r["seed"]for r in result))==50
    totals=dict(actions=sum(r["actions"]for r in result),success=sum(r["win"]for r in result),
                exact_object=sum(r["expected"]==r["observed"]for r in result),
                matches=[sum(r["nominal"][k]==r["actual"][k] for r in result)for k in range(3)])
    print(totals)
    return dict(controls=cases,samples=result,summary=totals)

if __name__=="__main__":
    data=export(B/"size-ranking-1207/physical-replay",B/"public")
    (B/"public/cabinet-routing-traces-1212.json").write_text(json.dumps(data,indent=1)+"\n")
