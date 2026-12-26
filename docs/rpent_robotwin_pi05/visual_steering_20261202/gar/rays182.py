"""Choose the least-displaced grasp consistent with an observed ray. Isolated first-grasp trials."""
import json,os,resource,sys,traceback
from pathlib import Path
import numpy as np

def ray_center(uv_xy,tcp,cam,mode):
    if mode=='turn':return tcp[:2]
    if mode=='half':return (uv_xy+tcp[:2])/2
    if mode!='ray':raise KeyError(mode)
    T=np.asarray(cam['extrinsic_cv'])[:3]
    eye=-np.linalg.solve(T[:,:3],T[:,3])
    # Same pixel over a point on the table and a point up to one finger above it.
    near=eye[:2]-uv_xy
    z=max(.741,float(tcp[2]+.03557))
    extent=(z-.741)/(eye[2]-.741)
    f=np.dot(tcp[:2]-uv_xy,near)/max(float(near@near),1e-10)
    return uv_xy+np.clip(f,0.,extent)*near

def run(kind,lane,n,stage):
    from contact182 import read,A,M,init,write,key,calibrate,fk,ARM
    import contact182
    from sim_cpu79 import prepare_physics
    prepare_physics()
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and os.environ['VK_DRIVER_FILES']=='/dev/null'
    sim=init()
    cal=calibrate()
    original=contact182.modify
    cases={key(r):r for r in read(M/'round181visual/scan.json')}
    cases.update(read(A/'unseen182.json')['selected'])
    audit=read(A/'pads182.json')['rows']
    tags=[r['tag'] for r in audit if r['old']!=r['new']or stage=='all']
    def alternative(arm,cmd,rgb,camera,scope,mode):
        j=int(np.flatnonzero(cmd[:,6]<.8)[0])
        tcp=fk(ARM,cmd[j:j+1,:6])[0]
        class Projection:
            def __getattr__(self,k):return getattr(scope,k)
            def locate(self,frame,projection):
                center=scope.locate(frame,projection)
                return ray_center(center,tcp,projection,mode)
        return original(arm,cmd,rgb,camera,Projection(),'early_pa')
    contact182.modify=alternative
    for tag in tags[lane::n]:
        for k in kind.split(','):
            target=A/'ray-tests'/tag/(k+'.json')
            if target.exists():continue
            r=contact182.check(sim,cases[tag],cal,k)
            write(target,r)
            print(tag,k,r['valid'],r.get('held'),r.get('height_mm'),flush=True)
if __name__=='__main__':
    os.nice(15);resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    try:run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]);os._exit(0)
    except Exception:traceback.print_exc();os._exit(1)
