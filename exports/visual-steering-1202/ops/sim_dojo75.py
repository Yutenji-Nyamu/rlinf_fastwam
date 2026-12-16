"""Archive-only geometry and timing comparisons. Head RGB at the test tick is for scoring only."""
import json,sys
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
root=Path(sys.argv[1])
sys.path.insert(0,str(root/'accel72/src'))
from sim_atlas66 import zbuf

def measurements():
    out={}
    for route in ['DE','DG']:
        results=[]
        for path in sorted((root/'accel67'/route).glob('*/case/worker/measurement.json')):
            a=json.loads(path.read_bytes())
            if a['condition']!='ref':continue
            sub=a['reset_nested']
            s=lambda k:sub[k]['seconds']
            n=lambda k:sub[k]['calls']
            count=a['nested_totals']['obs']['calls']-n('obs')
            render=a['nested_totals']['capture']['calls']-n('capture')
            # capture contains static renders that refresh the sensor. Do not count twice.
            results.append(dict(worker=int(path.parents[2].name),reset=a['reset_s'],camera=s('capture'),
                other_render=s('static')-s('capture'),physics=s('sim_step'),cpu_obs=s('obs'),
                reset_render_count=n('static'),reset_capture_count=n('capture'),reset_sim=n('sim_step'),
                h50=a['step_s'],execution_render=a['operations']['render'],execution_physics=a['operations']['physics'],
                capture_calls=render,obs_read_calls=count))
        out[route]=dict(n=len(results),mean={k:round(float(np.mean([x[k] for x in results])),3)for k in results[0] if k!='worker'},workers=results)
    return out

def gbuffer(g,p,view,h,w):
    ids=np.full((h,w),-1,'i')
    d=np.full(ids.shape,100.,'f')
    for k,r in enumerate(p):
        v=g['v'+str(k)]
        x=(v@Rotation.from_quat(r[3:]).as_matrix().T+(r[:3]-view[:3]))@Rotation.from_quat(view[[4,5,6,3]]).as_matrix()
        x[:,2]*=-1
        x[:,:2]*=[288.13254,-288.13254]
        x[:,:2]=x[:,:2]/np.maximum(x[:,2:],1e-7)+[w*.5-.5,h*.5-.5]
        zbuf(x,g['f'+str(k)].astype('i'),d,ids,k)
    return ids

def err(ref,test):
    return abs(ref.astype('f')-test).mean(-1)
def stats(error,mask):
    return [round(float(mask.mean()),5),round(float(error[mask].mean()),3) if mask.any() else None,
            round(float(error[mask].sum()/error.sum()),5) if error.sum() else None]

def study(j,work):
    folder=root/'accel61/policy3/0/case/worker'
    g=dict(np.load(folder/f'layout{j}/meshes.npz'))
    raw=[]
    for tick in (0,550,600):
        with np.load(folder/f'input{tick}.npz')as f:
            v=f['view'][j-4]
            pose=f['physics'+str(j)]
            rgb=f['main'][j]
        tag=gbuffer(g,pose,v,*rgb.shape[:2])
        raw.append((pose,tag,rgb,v))
    p0,tag0,rgb0,v0=raw[0]
    p1,t1,i1,v1=raw[1];p2,t2,i2,v2=raw[2]
    assert np.array_equal(v0,v1)and np.array_equal(v0,v2)
    def broad(m,r=9):return cv2.dilate(m.astype('uint8'),np.ones((r,r),'uint8'))>0
    move=broad((t1>=5)|(t2>=5),17)
    report=dict(item_motion_mm=np.round(np.linalg.norm(p1[:5,:3]-p2[:5,:3],axis=1)*1000,5).tolist(),
                angle_deg=np.round((Rotation.from_quat(p1[:5,3:]).inv()*Rotation.from_quat(p2[:5,3:])).magnitude()*180/np.pi,4).tolist(),
                native_550_600_outside_arms=stats(err(i1,i2),~move))
    if j!=7:return report
    for tick,(pose,tag,image,_) in zip((550,600),raw[1:]):
        old=np.load(root/'accel65'/f'filtered-uv-{tick}.npy')
        moving=np.zeros_like(tag0,dtype=bool)
        still=[]
        for idx,(a,b)in enumerate(zip(p0,pose)):
            if np.linalg.norm(a[:3]-b[:3])>.001 or abs(a[3:]@b[3:])<.99999:
                moving|=(tag==idx)|(tag0==idx)
            else:still.append(idx)
        # Reuse first-frame appearance only where both ray hits are static.
        same=(tag==tag0)&~broad(moving,9)
        pred=old.copy();pred[same]=rgb0[same]
        np.save(work/f'plate-{tick}.npy',pred)
        error=err(image,old)
        other=err(image,pred)
        regions=dict(robot=tag>=5,bottle=(tag>0)&(tag<5),bin=tag==0,background=tag<0)
        report[tick]=dict(unchanged=still,regions={k:stats(error,m)for k,m in regions.items()},
            static_error=stats(error,same),new_static_error=stats(other,same),old=float(error.mean()),new=float(other.mean()))
    return report

if __name__=='__main__':
    work=root/'accel75'
    work.mkdir(exist_ok=True)
    obj=dict(timing=measurements(),geometry={j:study(j,work)for j in range(4,8)})
    (work/'audit.json').write_text(json.dumps(obj,indent=2))
    print(json.dumps({k:v['mean']for k,v in obj['timing'].items()}),json.dumps(obj['geometry']))
