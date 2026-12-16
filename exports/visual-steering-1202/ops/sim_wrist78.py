"""Calibrate on a distinct Dojo recording and project independent objects into the two wrists."""
from pathlib import Path
import numpy as np
import cv2,sys,json
from scipy.spatial.transform import Rotation as R
root=Path(sys.argv[1])
sys.path.insert(0,str(root/'accel72/src'))
from sim_atlas66 import zbuf
cv2.setNumThreads(1)

def matrix(p):
    t=np.eye(4)
    t[:3,3]=p[:3];t[:3,:3]=R.from_quat(p[[4,5,6,3]]).as_matrix()
    return t

def calibrate(archive):
    data=[dict(np.load(archive/f'state{t}.npz'))for t in range(0,201,50)]
    mounts=[]
    for eye in [1,2]:
        names=[n.split('/env_0/')[-1]for n in json.loads((archive/'links.json').read_bytes())['links']]
        j=names.index('robot'+str(eye-1)+'/camera')
        poses=[np.linalg.inv(f['transforms'][j])@matrix(f['pose'+str(eye)]) for f in data]
        delta=np.stack([np.linalg.inv(poses[0])@p for p in poses[1:]])
        report=dict(link=names[j],mm=float(np.max(np.linalg.norm(delta[:,:3,3],axis=-1)))*1000,
                    degrees=float(np.max(np.degrees(R.from_matrix(delta[:,:3,:3]).magnitude()))))
        mounts.append((names[j],poses[0],data[0]['lens'+str(eye)],report))
    return mounts

def project(geo,world,eye,K,shape):
    h,w=shape
    depth=np.full((h,w),1e4,'f');tag=np.full((h,w),-1,'i')
    for j,T in enumerate(np.linalg.inv(eye)@world):
        p=geo[f'v{j}']@T[:3,:3].T+T[:3,3]
        p[:,2]*=-1
        p[:,:2]=p[:,:2]*[K[0,0],-K[1,1]]/p[:,2:].clip(.001)+K[:2,2]-.5
        zbuf(p,geo[f'f{j}'].astype('i'),depth,tag,j)
    return tag

def score(tag,rgb,side):
    own=range(5,16)if side==0 else range(16,27)
    mask=np.isin(tag,list(own)).astype('uint8')
    away=cv2.dilate(mask,np.ones((7,7),'uint8'))==0
    d=cv2.distanceTransform(255-cv2.Canny(rgb,40,90),cv2.DIST_L2,5)
    a=((tag>=0)&(tag<5)).astype('uint8')
    edge=(a!=cv2.erode(a,np.ones((3,3),'uint8')))&away
    n=int(edge.sum())
    return dict(n=n,err=round(float(np.minimum(d[edge],10).mean()),4)if n else None),edge

def run():
    dst=root/'accel78'
    p=root/'profile58/DE/spatial/worker/usd'
    q=root/'accel61/policy3/0/case/worker'
    fixed=calibrate(p)
    print([k[-1]for k in fixed],flush=True)
    print('raw files',[(n,np.load(q/(n+'600.npy')).shape)for n in ['anchor','act','candidate']],flush=True)
    out=[];fig=[];closed=[]
    for lane in range(4,8):
        src=q/f'layout{lane}'
        names=[n.split('/env_'+str(lane)+'/')[-1]for n in json.loads((src/'links.json').read_bytes())['links']]
        geo=dict(np.load(src/'meshes.npz'))
        previous=[None,None]
        for tick in range(0,601,50):
            with np.load(q/f'input{tick}.npz')as f:
                w=f[f'world{lane}'];imgs=f['wrists'][lane]
            for side,(link,offset,K,quality) in enumerate(fixed):
                eye=w[names.index(link)]@offset
                im=imgs[side]
                tag=project(geo,w,eye,K,im.shape[:2])
                if tick:
                    row,now=score(tag,im,side);old,then=score(previous[side],im,side)
                    other,_=score(tag,imgs[1-side],side)
                    out.append(dict(layout=lane-4,eye=side,t=tick,current=row,prior=old,other=other))
                    if lane==7 and tick in [550,600]:
                        parts=[]
                        for desc,points in [('native',None),('pose',now),('previous',then)]:
                            c=im.copy()
                            if points is not None:c[cv2.dilate(points.astype('uint8'),np.ones((3,3),'uint8'))>0]=[0,255,210]
                            c=cv2.resize(c,(360,270))
                            cv2.putText(c,f"{tick} {'L' if side==0 else 'R'} {desc}",(10,22),0,.55,(255,199,80),2)
                            parts.append(c)
                        fig.append(np.hstack(parts))
                previous[side]=tag
        print('lane',lane,flush=True)
    for tick in range(0,601,50):
        ref=np.load(q/f'anchor{tick}.npy')
        act=np.load(q/f'act{tick}.npy')
        if ref.shape==act.shape:
            err=np.degrees(np.sqrt(np.mean((ref-act)[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]]**2,axis=(1,2))))
            closed.append(dict(t=tick,degrees=err.tolist()))
    valid=[r for r in out if min(r[k]['n'] for k in ['current','prior'])>=80]
    summary={k:float(np.median([r[k]['err'] for r in valid]))for k in ['current','prior','other']}
    result=dict(mounts=[k[-1]for k in fixed],n=len(valid),median=summary,
            better=sum(r['current']['err']<r['prior']['err']for r in valid),rows=out,closed=closed)
    (dst/'wrist.json').write_text(json.dumps(result,indent=2))
    cv2.imwrite(str(dst/'wrist.jpg'),np.vstack(fig)[:,:,::-1])
    print(len(valid),summary,result['better'])
if __name__=='__main__':run()
