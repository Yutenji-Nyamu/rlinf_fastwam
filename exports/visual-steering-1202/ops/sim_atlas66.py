"""Diagnose missing surface colours on held-out front views. No native query RGB/depth in synthesis."""
from pathlib import Path
import json
import numpy as np
from numba import njit
import cv2

@njit
def zbuf(v,tri,d,labels,k):
    h,w=d.shape
    for i,j,r in tri:
        a,b,z=v[i];c,e,u=v[j];f,g,t=v[r]
        if min(z,u,t)<.01:continue
        x0=max(0,int(np.ceil(min(a,c,f))))
        x1=min(w-1,int(np.floor(max(a,c,f))))
        y0=max(0,int(np.ceil(min(b,e,g))))
        y1=min(h-1,int(np.floor(max(b,e,g))))
        det=(e-g)*(a-f)+(f-c)*(b-g)
        if abs(det)<1e-8:continue
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                l=((e-g)*(x-f)+(f-c)*(y-g))/det
                m=((g-b)*(x-f)+(a-f)*(y-g))/det
                n=1.-l-m
                if min(l,m,n)<-1.e-6:continue
                depth=1./(l/z+m/u+n/t)
                if depth<d[y,x]:
                    d[y,x]=depth
                    labels[y,x]=k

def illum(root):
    cap=json.loads((root/'capture.json').read_bytes())
    names=cap['links']
    ids=[i for i,k in enumerate(names) if not k.startswith('link_') and 'mouse' not in k]
    g=dict(np.load(root/'geo.npz'))
    data=[dict(np.load(root/f'f{i}.npz'))for i in (0,50,100,150,200,250)]
    out=[]
    warp=np.load(root/'compact.npz')['head_warp']
    for ix in [3,4,5]:
        q=data[ix]
        M=q['poses']
        cam=q['eye'][0]
        focus=q['K'][0,0,0]
        d=data[0]['empty_z'][0].copy()
        d[d<=.01]=999.
        tag=np.full(d.shape,-1,'i')
        h,w=d.shape
        for k,name in enumerate(names):
            T=np.linalg.inv(cam)@M[k]
            v=g[f'v{k}']@T[:3,:3].T+T[:3,3]
            v[:,2]*=-1
            v[:,:2]=v[:,:2]*np.array([focus,-focus])/np.maximum(v[:,2:],1e-7)+[w/2-.5,h/2-.5]
            zbuf(v,g[f'f{k}'].astype('i'),d,tag,k)
        arm=np.isin(tag,ids)
        yy,xx=np.where(arm)
        link=tag[yy,xx]
        P=np.stack([(xx+.5-w/2)/focus,(h/2-yy-.5)/focus,-np.ones(len(xx))],1)*d[yy,xx,None]
        T=(np.linalg.inv(M)@cam)[link]
        local=(T[:,:3,:3]@P[...,None])[...,0]+T[:,:3,3]
        covered=np.zeros(len(xx),bool)
        new=warp[ix].copy()
        def measure():
            return float(np.abs(new[arm].astype('f')-q['rgb'][0][arm]).mean())
        rec={'step':ix*50,'pixels':int(arm.sum()),'mae':measure(),'source':[]}
        for source in range(3):
            src=data[source]
            for eye in range(3):
                tr=(np.linalg.inv(src['eye'][eye])@src['poses'])[link]
                pos=(tr[:,:3,:3]@local[...,None])[...,0]+tr[:,:3,3]
                z=-pos[:,2]
                x,y=np.floor(pos[:,:2]*np.array([1,-1])*src['K'][eye,0,0]/np.maximum(z[:,None],.001)+[w/2,h/2]).astype('i').T
                ok=(~covered)&(x>=0)&(x<w)&(y>=0)&(y<h)&(z>.01)
                x=np.clip(x,0,w-1);y=np.clip(y,0,h-1)
                ok&=abs(src['z'][eye][y,x]-z)<.005
                new[yy[ok],xx[ok]]=src['rgb'][eye][y[ok],x[ok]]
                covered|=ok
            rec['source'].append([50*source,float(covered.mean()),measure()])
        cv2.imwrite(str(root/f'atlas{ix}.png'),new[:,:,::-1])
        out.append(rec)
    (root/'atlas.json').write_text(json.dumps(out))
    print(out)
if __name__=='__main__':
    import sys
    illum(Path(sys.argv[1]))
