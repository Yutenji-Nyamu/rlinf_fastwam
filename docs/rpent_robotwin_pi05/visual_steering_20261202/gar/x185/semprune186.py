"""Isolated CPU ablations of one stable sparse contact or bend template per scene."""
import os,sys,argparse,subprocess,contextlib,traceback
from pathlib import Path
import semfinal186 as base
from semfinal186 import se
import semfinal186_report as first

OUT=se.H/'semprune186'
MODES=('full','drop_xyz','drop_rot6d','drop_jaw','drop_waypoint')


def panel(n):
    tasks=[]
    for t,task in enumerate(se.panel()):
        accepted=[]
        for s,*_ in task['cases']:
            q=first.row(t,s,task)
            if q['recipe'] not in ('contact','bend','base_extra8','base_extra16'):
                continue
            accepted.append((t,s,q['recipe'],q['guides']))
            if len(accepted)==n:break
        tasks.append(accepted)
    return [task[i]for i in range(n)for task in tasks if i<len(task)]


def original(t,s,name,arms):
    a=se.read(se.OUT/f'{t}-{s}.json')
    row,raw,w,route=base.get_route(a,arms)
    marks=se.marks(raw,t)
    for (side,j,k),label in list(marks.items()):
        if j==2 and label in ('grasp','release'):
            for c in (0,1):marks[side,c,k]=label+'_end'
    if name=='bend':
        for side in range(2):
            times=sorted([0]+[k for h,j,k in marks if h==side and j==0])
            for lo,hi in zip(times,times[1:]):
                if hi-lo<24:continue
                xyz=route[lo:hi+1,side,:3]
                err=np.linalg.norm(xyz-np.linspace(xyz[0],xyz[-1],hi-lo+1),axis=1)
                if err.max()>.01:
                    for j in (0,1):marks[side,j,lo+int(err.argmax())]='bend'
    elif name.startswith('base_extra'):
        for _ in range(int(name.split('extra')[1])):
            if not base.add(route,marks):break
    return a,row,raw,w,route,marks


def run(scene,mode,arms):
    t,s,name,count=scene
    a,row,raw,w,route,marks=original(t,s,name,arms)
    assert len({(h,j==2,k)for h,j,k in marks})==count
    lo,hand=min((k,h)for (h,j,k),tag in marks.items()if j==0 and tag=='grasp_pose')
    hi=min(k for (h,j,k),tag in marks.items()if h==hand and tag=='grasp' and k>=lo)
    if mode=='drop_waypoint':
        # Remove just one intermediate bend. On contact templates use the first approach.
        order=['bend','pose_bend','approach_grasp']
        _,at,side=min((order.index(v),k,h)for (h,j,k),v in marks.items() if j==0 and v in order)
        keys=[(side,0,at),(side,1,at)]
    else:
        keys={'full':[],'drop_xyz':[(hand,0,lo)],'drop_rot6d':[(hand,1,lo)],
              'drop_jaw':[(hand,2,hi)]}[mode]
    removed=[(h,j,k,marks.pop((h,j,k)))for h,j,k in keys]
    y=se.interp(route,marks)
    cmd,err=se.arm183.project(arms,raw[0],y[1:],pad=0.)
    if mode=='full' and name.startswith('base_extra'):
        prior=se.read(base.OUT/'base'/f'{t}-{s}.json')
        assert prior['trials'][name.split('_')[1]]['command_sha256']==se.digest(cmd)
    result,tr,_=se.sim.replay(t,s,row,cmd,0,w)
    assert result['error']<1e-5
    return dict(t=t,seed=s,recipe=name,budget=count,mode=mode,source_hash=a['source_hash'],
        sha=se.digest(cmd),removed=removed,first_hand=hand,grasp=lo,close=hi,ok=bool(result['ok']),
        stable=bool(result['stable'] and result['ok']),n=result['n'],
        max_lift_mm=(1000*(tr['w'][:,:-2,2]-tr['w'][0,:-2,2]).max(0)).round(1).tolist())


def lane(args):
    global np
    import numpy as np
    import arm183,rebuild
    from scipy.spatial.transform import Rotation,Slerp
    from sim_cpu79 import prepare_physics
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and os.environ.get('VK_DRIVER_FILES')=='/dev/null'
    os.nice(10)
    base.np=se.np=np
    se.sim,se.arm183,se.Rotation,se.Slerp=rebuild,arm183,Rotation,Slerp
    prepare_physics()
    rebuild.init()
    arms=arm183.load(se.H/'x185/kinematics.npz')
    errors=0
    work=[(scene,mode)for scene in se.read(OUT/'scenes.json') for mode in MODES]
    for scene,mode in work[args.lane::args.jobs]:
        path=OUT/mode/f'{scene[0]}-{scene[1]}.json'
        if path.exists():continue
        try:
            with open(os.devnull,'w')as log,contextlib.redirect_stdout(log):
                rec=run(scene,mode,arms)
            se.save(path,rec)
            print(path.name,mode,rec['ok'],rec['stable'],flush=True)
        except Exception:
            errors+=1
            traceback.print_exc()
    return bool(errors)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--scenes',type=int,default=4)
    p.add_argument('--jobs',type=int,default=15)
    p.add_argument('--lane',type=int)
    args=p.parse_args()
    assert __debug__ and 1<=args.jobs<=16
    if args.lane is not None:
        try:os._exit(int(lane(args)))
        except BaseException:
            traceback.print_exc()
            os._exit(1)
    from cpu import AP,B,cfg
    scenes=panel(args.scenes)
    if (OUT/'scenes.json').exists():assert se.read(OUT/'scenes.json')==list(map(list,scenes))
    else:se.save(OUT/'scenes.json',scenes)
    print('fixed',scenes,flush=True)
    env=dict(cfg,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    procs=[subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),*sys.argv[1:],'--lane',str(i)],
                            cwd=B/'rpent',env=env)for i in range(args.jobs)]
    sys.exit(int(any([p.wait() for p in procs])))


if __name__=='__main__':main()
