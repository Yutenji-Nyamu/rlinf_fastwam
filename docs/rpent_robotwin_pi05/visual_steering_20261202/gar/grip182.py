"""Predicted projected clearance from the first head image and planned closing pose."""
import json,os
import numpy as np
from clearance182 import A,V,inputs,rootof,key,read,ARM,fk,orientation,short_axis,calibrate,silhouette,tabletop_points

def projection(rgb,camera,plan,cal):
    closing=np.flatnonzero(plan[:,6]<.8)
    if not len(closing):return None
    j=int(closing[0])
    q=plan[j:j+1,:6]
    offset=fk(ARM,q)[0,:2]
    palm=orientation(q)[0,:2,1];palm=palm/max(np.linalg.norm(palm),1e-6)
    pts=tabletop_points(silhouette(rgb,cal),camera)
    if len(pts)<16:return None
    theta=np.deg2rad(short_axis(pts))
    target=np.r_[np.cos(theta),np.sin(theta)]
    center=cal.locate(rgb,camera)
    def span(location,direction):
        rel=(pts-location)*1000
        lateral=rel@direction
        profile=lateral[np.abs(rel@np.array([-direction[1],direction[0]]))<10.]
        if len(profile)<6:return 0.
        return float(np.max(np.abs(np.percentile(profile,[1,99]))))
    at=span(offset,palm);centered=span(center,palm);turned=span(center,target)
    w,h=np.diff(np.percentile(1000*pts@np.array([target,[-target[1],target[0]]]).T,[1,99],axis=0),axis=0)[0]
    alpha=(theta-np.arctan2(palm[1],palm[0])+np.pi/2)%np.pi-np.pi/2
    return dict(angle=float(np.rad2deg(alpha)),offset_mm=float(np.linalg.norm(offset-center)*1000),
           close=j,at_mm=at,centered_mm=centered,turned_mm=turned,ratio=float(h/max(1e-6,w)))
def change_axis(r):
    # At least 45 degrees to the short axis, more than one pad thickness of
    # extra room, and an object that can fit a 90 mm jaw after the change.
    return bool(r and abs(r['angle'])>=45 and r['turned_mm']<45<r['at_mm']
                and r['at_mm']-r['turned_mm']>=10)

if __name__=='__main__':
    os.nice(12)
    cal=calibrate()
    rows={}
    for case in read(V/'scan.json'):
        scene=rootof(case)
        rgb,_,_,q=inputs(scene,0)
        rows[key(case)]=projection(rgb,read(scene/'initial.json')['camera'],q,cal)
    (A/'projected182.json').write_text(json.dumps(rows,allow_nan=False))
    print(len(rows),sum(r is not None for r in rows.values()),flush=True)
