"""Compare native head contours against actual synchronized physical links on four closed loops."""
import sys,json,time
from pathlib import Path
import numpy as np,cv2
from scipy.spatial.transform import Rotation
from sim_dojo75 import gbuffer
cv2.setNumThreads(1)

def edge(tag):
    a=(tag>=5).astype('uint8')
    return (a-cv2.erode(a,np.ones((3,3),'uint8')))>0

def error(rgb,pred):
    c=cv2.Canny(rgb,40,90)
    d=cv2.distanceTransform(255-c,cv2.DIST_L2,5)
    return [round(float(np.minimum(10,d[x]).mean()),4) for x in pred]

def study(root):
    src=root/'accel61/policy3/0/case/worker'
    out=root/'accel77'
    out.mkdir(exist_ok=True)
    rows=[];fig=[]
    for j in range(4,8):
        geo=dict(np.load(src/f'layout{j}/meshes.npz'))
        prior=None
        for tick in range(0,601,50):
            with np.load(src/f'input{tick}.npz')as arch:
                xyz=arch[f'physics{j}'].astype(float)
                world=arch[f'world{j}']
                camera=arch['view'][j-4]
                rgb=arch['main'][j]
            h,w=rgb.shape[:2]
            usd=np.c_[world[:,:3,3],Rotation.from_matrix(world[:,:3,:3]).as_quat()]
            tag=gbuffer(geo,xyz,camera,h,w)
            current=edge(tag)
            static=edge(gbuffer(geo,usd,camera,h,w))
            if prior is not None:
                last,prev=prior
                # The other two poses are interpolation probes, not measured intermediate frames.
                rot=Rotation.from_quat(xyz[:,3:])
                v=(rot.inv()*Rotation.from_quat(last[:,3:])).as_rotvec()
                alt=[]
                for alpha in (.04,.12):
                    pose=np.c_[xyz[:,:3]+alpha*(last[:,:3]-xyz[:,:3]),(rot*Rotation.from_rotvec(v*alpha)).as_quat()]
                    alt.append(edge(gbuffer(geo,pose,camera,h,w)))
                scores=error(rgb,[current,*alt,prev,static])
                rows.append(dict(layout=j-4,tick=tick,errors=scores,edge_px=int(current.sum()),
                                 usd_shift_mm=round(float(np.linalg.norm(xyz[5:,:3]-usd[5:,:3],axis=1).max()*1000),3)))
                if j==7 and tick in [550,600]:
                    cells=[]
                    for label,mask in [('native',None),('physics',current),('previous',prev),('USD',static)]:
                        im=rgb.copy()
                        if mask is not None:im[mask]=(0,250,226)
                        im=cv2.resize(im,(400,300))
                        cv2.putText(im,f'{tick}  {label}',(12,24),cv2.FONT_HERSHEY_SIMPLEX,.58,(255,200,110),2)
                        cells.append(im)
                    fig.append(np.hstack(cells))
            prior=xyz,current
        print('done',j,flush=True)
    cv2.imwrite(str(out/'align.jpg'),np.vstack(fig)[:,:,::-1])
    e=np.array([r['errors'] for r in rows])
    report=dict(order=['current','interpolate4pct','interpolate12pct','previous50','usd'],frames=len(rows),
                mean=e.mean(0).tolist(),median=np.median(e,axis=0).tolist(),best=np.bincount(e.argmin(1),minlength=5).tolist(),rows=rows)
    (out/'align.json').write_text(json.dumps(report,indent=2))
    print(report['mean'],report['best'])
if __name__=='__main__':study(Path(sys.argv[1]))
