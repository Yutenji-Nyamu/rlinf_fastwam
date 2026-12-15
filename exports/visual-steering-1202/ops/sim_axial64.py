"""First-view axial color for a displaced bottle. Diagnostic only."""
import numpy as np
import json,zipfile,sys
from pathlib import Path
from sim_ground64 import Table,cv2,transform

def paint(m,j,pose,mask,base):
    # Approximate the symmetry axis from the bottle's geometry. Keep the two
    # ends distinct so a lid is never transferred to the base.
    verts=m.xyz[j].astype('f')
    axis=np.linalg.eigh(np.cov(verts.T))[1][:,-1]
    axis0=verts@axis
    center=(verts.min(0)+verts.max(0))*.5
    ends=center+(np.array([axis0.min(),axis0.max()])[:,None]-center@axis)*axis
    def coord(p,valid):
        y=(ends@transform(p).T+(p[:3]-m.camera))@m.R
        pix=y[:,:2]*[m.f,-m.f]/(-y[:,2:])+[320,240]
        v=pix[1]-pix[0]
        ij=np.argwhere(valid)[:,::-1]
        b=np.clip((ij-pix[0])@v/max(1,v@v),0.,1.)
        return b*y[0,2]/(y[1,2]*(1-b)+y[0,2]*b)
    valid=cv2.erode(m.start[j],np.ones((7,7),np.uint8))>0
    a=coord(m.pose[j],valid)
    colors=m.first[valid].astype('f')
    bins=np.linspace(.01,.99,40)
    rows=[];c=[]
    for b in bins:
        w=abs(a-b)<.025
        if w.sum()>=4:
            rows.append(np.median(colors[w],axis=0));c.append(b)
    if len(c)<8:return base
    good=mask>0
    t=coord(pose[j],good)
    dst=base.copy()
    dst[good]=np.stack([np.interp(t,c,k)for k in np.array(rows).T],1).round().astype('uint8')
    blend=cv2.GaussianBlur(good.astype('f'),(7,7),1.25)[:,:,None]*.85
    return np.clip(base+(dst.astype('f')-base)*blend,0,255).round().astype('uint8')

def run(root):
    cv2.setNumThreads(1)
    f=root.parent/'accel61/policy3/0/case/worker'
    plate=np.load(root.parent/'profile58/DE/spatial/worker/usd/plate0.npz')['im0']
    start=np.load(f/'input0.npz')
    models=[Table(f,i,start['main'][i],start['view'][i-4],start[f'physics{i}'],plate)for i in range(4,8)]
    rows=[]
    with zipfile.ZipFile(root/'axial.zip','w') as z:
        for t in range(50,700,50):
            q=np.load(f/f'input{t}.npz')
            base=np.load(root/'table'/f'views{t}.npz')['shadow']
            for i,m in enumerate(models):
                pp=q[f'physics{i+4}'];masks=m.masks(pp)
                rgb=base[i]
                native=q['main'][i+4]
                robot=np.maximum.reduce([masks[n] for n,p in enumerate(m.prim)if '/robot' in p])
                for j in m.bottles:
                    # Only act on displaced bottles resting above the table, free of gripper occlusion.
                    if pp[j,2]<.74 or pp[j,2]>.9 or np.linalg.norm(pp[j,:3]-m.pose[j,:3])<.02:continue
                    region=masks[j] & (1-robot)
                    inside=cv2.erode(region,np.ones((7,7),np.uint8))>0
                    if not inside.any():continue
                    alt=paint(m,j,pp,region,rgb)
                    def mae(a):return float(abs(a[inside].astype('f')-native[inside]).mean())
                    rows.append(dict(step=t,layout=i,bottle=j,base=mae(rgb),paint=mae(alt)))
                    rgb=alt
                if (i,t) in ((0,200),(3,550),(3,600),(1,350)):
                    z.writestr(f'{i}-{t}.jpg',cv2.imencode('.jpg',rgb[:,:,::-1],[1,96])[1].tobytes())
    (root/'axial.json').write_text(json.dumps(rows))
    print('axial',len(rows),[np.mean([v[k] for v in rows])for k in ['base','paint']])
    print([v for v in rows if v['step'] in (200,550)][:5])
if __name__=='__main__':run(Path(sys.argv[1]))
