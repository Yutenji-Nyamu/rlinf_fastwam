"""Where does the original renderer change the decision? Input interventions only.

All candidate frames in this diagnostic deliberately read a current native image.
No images produced here may be used as a rendering implementation or a speed result.
"""
import sys
from pathlib import Path
import cv2
import numpy as np
from sim_regions82 import main,mesh
from sim_plate84 import tabletop,expand


def partition(triangles,state,view):
    from sim_dojo75 import gbuffer
    g=gbuffer(triangles,state,view,480,640)
    plane,on=tabletop(view)
    other=~expand(g>=1,2)
    table=on&(g<0)&other
    # The bin is behind the near edge in some layouts. A projected bin silhouette
    # without table depth would count the table as part of the bin.
    from sim_plate84 import labels
    front,_=labels(triangles,state,view)
    drum=other&(front==0)
    table|=on&other&(front<0)
    far=other&~(table|drum)
    assert ((table.astype(int)+drum+far)==other).all()
    return table,drum,far,other


def probe(out,key,synthetic):
    folder,t,i,layout=key
    p=out.parents[1]/'accel65'/folder/'case/worker'
    with np.load(p/f'input{t}.npz')as f:
        pose=f[f'physics{i}']
        v=f['view'][i-4]
        native=f['main'][i]
    pieces=partition(mesh(p/f'layout{i}'),pose,v)
    diff=native.astype('f')-synthetic
    low=cv2.GaussianBlur(diff,(0,0),5)
    smooth=low@np.array([.2126,.7152,.0722],'f')
    views={}
    report={}
    for tag,mask in zip(('table','drum','far','context'),pieces):
        views[tag]=np.where(mask[...,None],native,synthetic)
        report[tag]=dict(size=int(mask.sum()),mae=float(abs(diff[mask]).mean())if mask.any()else 0.)
    rest=pieces[-1]
    def apply(x):
        return np.clip(np.round(synthetic+np.where(rest[...,None],x,0)),0,255).astype('uint8')
    views.update(shading=apply(smooth[...,None]),low=apply(low),fine=apply(diff-low))
    return views,report


if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]),probe)
