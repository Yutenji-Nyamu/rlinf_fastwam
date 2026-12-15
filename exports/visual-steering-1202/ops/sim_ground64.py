"""Fixed-head Dojo, RGB from reset and empty tabletop, poses of current rigid links.
Only reset pixels are calibrated. A current native image is never an argument.
"""
import json
import numpy as np
import cv2
from scipy.spatial.transform import Rotation

def transform(x):
    return Rotation.from_quat(x[-4:]).as_matrix()

def grow(m,n):
    return cv2.dilate(m,np.ones((n,n),np.uint8))

class Table:
    def __init__(self,folder,i,first,view,pose,plate,f=288.13254):
        self.prim=json.loads((folder/f'layout{i}/links.json').read_bytes())['links']
        with np.load(folder/f'layout{i}/meshes.npz') as g:
            self.xyz=[g[f'v{j}'].astype('f') for j in range(len(self.prim))]
        self.camera=view[:3]
        self.R=Rotation.from_quat(view[[4,5,6,3]]).as_matrix()
        self.f=f
        self.first=first.copy()
        self.pose=pose.copy()
        self.start=self.masks(pose)
        self.bottles=[j for j,v in enumerate(self.prim) if '/bottle/' in v]
        assert len(self.bottles)==4
        self.plate=plate.copy()
        H,W=first.shape[:2]
        board=np.zeros((H,W),np.uint8)
        cv2.fillConvexPoly(board,np.array([[194,82],[470,82],[639,417],[57,417]],np.int32),1)
        self.board=board
        # Align the clean tabletop to the lighting of this reset without
        # transferring contact shadows from movable objects or the arms.
        covered=np.maximum.reduce([m for j,m in enumerate(self.start) if '/dustbin' not in self.prim[j]])
        ok=(board>0)&(grow(covered,41)==0)
        delta=first.astype('f')-plate.astype('f')
        ok&=np.max(abs(delta),-1)<45
        offset=np.median(delta[ok],axis=0) if ok.sum()>100 else 0
        self.clear=(plate.astype('f')+offset).clip(0,255).astype('uint8')
    def masks(self,pose):
        masks=[]
        for x,p in zip(self.xyz,pose):
            m=np.zeros(self.first.shape[:2],np.uint8)
            if np.isfinite(p).all() and np.linalg.norm(p[3:])>.7:
                y=(x@transform(p).T+(p[:3]-self.camera))@self.R
                y=y[y[:,2]<-.03]
                if len(y)>2:
                    uv=y[:,:2]*[self.f,-self.f]/(-y[:,2:])+[320,240]
                    cv2.fillConvexPoly(m,cv2.convexHull(np.rint(uv).astype(np.int32)),1)
            masks.append(m)
        return masks
    def variants(self,image,pose):
        masks=self.masks(pose)
        gone=np.zeros_like(self.board)
        fixed=gone.copy()
        live=gone.copy()
        arms=gone.copy()
        for j,name in enumerate(self.prim):
            if j in self.bottles:
                a,b=self.pose[j],pose[j]
                if np.linalg.norm(a[:3]-b[:3])<.003 and abs(a[3:]@b[3:])>.998:
                    fixed|=masks[j]
                else:
                    gone|=self.start[j]
                    live|=masks[j]
            elif '/robot' in name:
                arms|=masks[j]
        valid=(self.board>0)&(grow(live|arms|fixed,5)==0)
        def blend(src,target,m):
            w=cv2.GaussianBlur(m.astype('f'),(11,11),2)[...,None]
            return (src+(target.astype('f')-src)*w).clip(0,255).round().astype('uint8')
        clean=blend(image,self.clear,(grow(gone,53)>0)&valid)
        hold=(grow(fixed,5)>0)&(grow(live|arms,5)==0)
        stable=blend(clean,self.first,hold)
        broad=blend(image,self.clear,valid)
        broad=blend(broad,self.first,hold)
        # Objects below the tabletop cannot be in front of the desk.
        # Use the reset pixels along the left table edge except for moving arms
        # and bottles that are above the work surface.
        y,x=np.ogrid[:image.shape[0],:image.shape[1]]
        top=self.pose[self.bottles,2].min()-.04
        high=arms.copy()
        for j in self.bottles:
            if pose[j,2]>top-.09: high|=masks[j]
        left=(x<180)&(y>95)&(y<410)
        edge=blend(stable,self.first,left&(grow(high,7)==0)&(self.board>0))
        return dict(shadow=clean,stable=stable,board=broad,edge=edge)
