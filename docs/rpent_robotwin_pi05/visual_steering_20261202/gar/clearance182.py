"""First-contact shadow decision from a calibrated head RGB and a proposed left-arm path."""
import json,sys,os,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from measure182 import A,V
sys.path[:0]=[str(V),str(A.parent)]
from vision181 import key,inputs,rootof,read,ARM,fk
from collect178 import calibrate
from vision109 import silhouette,tabletop_points,short_axis

def orientation(joints):
    # Same product of rotations as the position-only drawer calibration.
    r=np.broadcast_to(np.asarray(ARM['tip'])[:3,:3],(len(joints),3,3))
    for i in reversed(range(6)):
        v=(joints[:,i]-ARM['q0'][i])[:,None]*np.asarray(ARM['axes'][i])
        r=Rotation.from_rotvec(v).as_matrix()@r
    return r

def approach(rgb,cam,plan,finder):
    cloud=tabletop_points(silhouette(rgb,finder),cam)
    if len(cloud)<16:return None
    center=finder.locate(rgb,cam)
    closing=np.flatnonzero(plan[:,6]<.80)
    if not closing.size:return None
    # Check approach through the first closing command, with the fingers still open.
    q=plan[:closing[0]+1,:6]
    delta=fk(ARM,q);axes=orientation(q)
    # Aloha geometry: TCP at 120 mm, outer endpoint at 84.57 + 71 mm.
    tip=delta+axes[:,:,0]*.03557
    d=axes[:,:2,1];d=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-5)
    tangent=np.c_[-d[:,1],d[:,0]]
    # Fixed table 740 mm high. At the narrow distal pad the transverse extent is 8–10 mm.
    # Use the central 98% of each local projected profile instead of a single noisy extreme.
    near=np.flatnonzero(tip[:,2]<.775)
    if not len(near):return None
    x=tip[near,:2]
    axis=d[near];coplanar=cloud[None]-x[:,None]
    span=np.sum(coplanar*axis[:,None],axis=-1)
    across=np.sum(coplanar*tangent[near,None],axis=-1)
    extent=[];blocked=[]
    for s,z in zip(span,across):
        valid=s[abs(z)<.010]
        if len(valid)<6:
            extent.append(0.);blocked.append(0)
        else:
            edge=np.max(np.abs(np.percentile(valid,[1,99])))
            extent.append(1000*edge)
            blocked.append(np.count_nonzero((abs(valid)>=.045)&(abs(valid)<=.050)))
    distance=(np.linalg.norm(x-center,axis=-1)*1000).min()
    return dict(close=int(len(q)),bottom=float(tip[near,2].min()*1000),center_min=float(distance),
        edge=max(extent),overlap=int(max(blocked)),crossings=int(sum(n>=4 for n in blocked)),
        at_edge=float(extent[-1]),signed_offset=float(1000*(tip[-1,:2]-center)@d[-1]),
        short_deg=float(short_axis(cloud)),samples=len(cloud))

def main():
    finder=calibrate();rows={}
    info={r['tag']:r for r in read(A/'alarm-log182.json')}
    for case in read(V/'scan.json'):
        root=rootof(case)
        cam=read(root/'initial.json')['camera']
        rgb,_,state,plan=inputs(root,0)
        raw=approach(rgb,cam,plan,finder)
        rows[key(case)]=raw
    fail=[k for k,v in info.items() if v['issue']=='fall'and v['remaining']]
    success=[k for k,v in info.items()if v['won']]
    test=lambda k:k in fail
    print('find',len(rows),len(fail),len(success),sum(x is None for x in rows.values()))
    for col in ('bottom','edge','overlap','crossings','at_edge','signed_offset','center_min'):
        f=[round(rows[k][col],2)if rows[k]else None for k in fail]
        x=[rows[k][col]for k in success if rows[k]]
        print(col,'fail',f,'success',np.round(np.percentile(x,[25,50,75,90,95,99]),2))
    (A/'clearance182.json').write_text(json.dumps(rows,allow_nan=False))
if __name__=='__main__':main()
