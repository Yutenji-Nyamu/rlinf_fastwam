"""Do not use forward kinematics of commanded joints as measured wrist positions."""
from pathlib import Path
import numpy as np
import json,sys
from drawer_tools import functions
from action_bridge import project

def measure(episodes,fk,cam):
    rows=[]
    out={}
    for idx,(state,measured) in enumerate(episodes):
        for j,side in enumerate(('left','right')):
            cmd=np.stack([fk(side,q[j*7:j*7+6])[:3]for q in state])
            measured_arm=np.array(measured[j])
            diff=np.linalg.norm(cmd-measured_arm,axis=1)*1000
            speed=np.linalg.norm(np.diff(cmd,axis=0,prepend=cmd[:1]),axis=1)*1000
            moving=speed>2
            pix=np.linalg.norm(project(cmd,cam)-project(measured_arm,cam),axis=1)
            if idx==0 and not j:
                out["demo0"]=[dict(t=k,target=project(cmd[k],cam).round(2).tolist(),
                    actual=project(measured_arm[k],cam).round(2).tolist(),mm=round(float(diff[k]),2),
                    px=round(float(pix[k]),2)) for k in (101,151,201,221,246,271)]
            distances=[]
            for delay in range(9):
                ref=cmd[np.maximum(0,np.arange(len(cmd))-delay)]
                distances.append(np.linalg.norm(measured_arm-ref,axis=1)*1000)
            rows.append(np.column_stack([np.full(len(cmd),j),speed,pix,*distances]))
    a=np.vstack(rows)
    for j,side in enumerate(('left','right')):
        for mode,m in [('all',np.ones(len(a),bool)),('moving',a[:,1]>2),('rest',a[:,1]<.01)]:
            x=a[(a[:,0]==j)&m]
            out[side+'_'+mode]=dict(n=len(x),px=np.percentile(x[:,2],[50,90,99]).round(2).tolist(),
                mm=np.percentile(x[:,3],[50,90,99]).round(2).tolist(),
                compare_lags_median=np.median(x[:,3:],axis=0).round(2).tolist(),
                compare_lags_mean=np.mean(x[:,3:],axis=0).round(2).tolist())
    return out

if __name__=="__main__":
    z=Path(sys.argv[1])
    path=z.parents[1]/"ops/cabinet_cpu_replay.py"
    api=dict(__name__="__main__",__file__=str(path))
    exec(compile(path.read_text().split('if __name__=="__main__":')[0],str(path),"exec"),api)
    api["enable"]()
    ep=api['restore'](0)
    fk,_=functions(ep.task.robot)
    root=api['EVALUATION']/'cabinet-placement75-early-36000-cabinet-train-origin192-v1/formal/A/seed-0'
    camera=json.loads((root/'initial.json').read_bytes())['camera']
    print("STATS="+json.dumps(measure(json.load(sys.stdin),fk,camera)))
