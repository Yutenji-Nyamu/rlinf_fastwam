"""Test a local contact shadow for displaced, resting bottles on the calibrated table."""
import numpy as np
import json,zipfile,sys
from pathlib import Path
from sim_ground64 import grow,Table,cv2,transform

def run(root):
    cv2.setNumThreads(1)
    f=root.parent/'accel61/policy3/0/case/worker'
    plate=np.load(root.parent/'profile58/DE/spatial/worker/usd/plate0.npz')['im0']
    start=np.load(f/'input0.npz')
    models=[Table(f,i,start['main'][i],start['view'][i-4],start[f'physics{i}'],plate)for i in range(4,8)]
    rows=[]
    with zipfile.ZipFile(root/'contact.zip','w') as z:
        for t in range(50,700,50):
            q=np.load(f/f'input{t}.npz')
            base=np.load(root/'table'/f'views{t}.npz')['shadow']
            for i,m in enumerate(models):
                pp=q[f'physics{i+4}'];masks=m.masks(pp)
                rgb=base[i]
                coverage=np.maximum.reduce(masks)
                table=((coverage==0)&(m.board>0))
                native=q['main'][i+4]
                robot=np.maximum.reduce([masks[n] for n,p in enumerate(m.prim)if '/robot' in p])
                for j in m.bottles:
                    # Only act on displaced bottles resting above the table, free of gripper occlusion.
                    if pp[j,2]<.74 or pp[j,2]>.9 or np.linalg.norm(pp[j,:3]-m.pose[j,:3])<.02:continue
                    region=masks[j] & (1-robot)
                    inside=cv2.erode(region,np.ones((7,7),np.uint8))>0
                    if not inside.any():continue
                    if pp[j,2]>.818:continue
                    # The rendered foreground remains unchanged. Measure the uncovered
                    # ring around the current opaque silhouette independently.
                    u=region.astype('f')
                    fall=cv2.warpAffine(u,np.float32([[1,0,1],[0,1,4]]),(640,480))
                    soft=.55*cv2.GaussianBlur(fall,(25,25),5)+.3*cv2.GaussianBlur(u,(11,11),2)
                    inside=(grow(region,25)>0)&table
                    if not inside.any():continue
                    alt=np.rint(rgb*(1-soft*table)[:,:,None]).clip(0,255).astype(np.uint8)
                    def mae(a):return float(abs(a[inside].astype('f')-native[inside]).mean())
                    rows.append(dict(step=t,layout=i,bottle=j,base=mae(rgb),paint=mae(alt)))
                    rgb=alt
                if (i,t) in ((0,200),(3,550),(3,600),(1,350)):
                    z.writestr(f'{i}-{t}.jpg',cv2.imencode('.jpg',rgb[:,:,::-1],[1,96])[1].tobytes())
    (root/'contact.json').write_text(json.dumps(rows))
    print('contact',len(rows),[np.mean([v[k] for v in rows])for k in ['base','paint']])
    print([v for v in rows if v['step'] in (200,550)][:5])
if __name__=='__main__':run(Path(sys.argv[1]))
