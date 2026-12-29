"""CPU-only physical replay of reduced plans. Preserve every original scene receipt."""
from pathlib import Path
import os,sys,subprocess,traceback,contextlib,argparse
import semfinal186_report as first
import semfinal186 as base
from semfinal186 import se
import semprune186 as single

OUT=se.H/'semreduce186'


def panel():
    out=[]
    for t,task in enumerate(se.panel()):
        for i,(s,*_)in enumerate(task['cases']):
            z=first.row(t,s,task)
            if z['sparse']:out.append((i,t,s,z['recipe'],z['guides'],z['from_source']))
    assert len(out)==213
    return sorted(out)


def source(info,arms):
    _,t,s,name,count,owner=info
    if name in ('contact','bend','base_extra8','base_extra16'):
        a,row,raw,w,route,marks=single.original(t,s,name,arms)
    else:
        root=se.OUT/f'{t}-{s}.json'
        if name=='second_event':root=base.alt.OUT/f'{t}-{s}/{owner}.json'
        if name.startswith('alternate'):root=base.alt.OUT/f'{t}-{s}/result.json'
        a=se.read(root)
        row,raw,w,route=base.get_route(a,arms)
        marks=se.marks(raw,t)
        if name.startswith('alternate_extra'):
            for (hand,j,k),v in list(marks.items()):
                if j==2 and v in ('grasp','release'):
                    for field in (0,1):marks[hand,field,k]=v+'_end'
            for _ in range(int(name.split('extra')[1])):
                if not base.add(route,marks):break
        else:assert name in ('event','second_event')
    assert a['source']==owner and count==size(marks)
    return a,row,raw,w,route,marks


def size(marks):
    return len({(h,k,f==2)for h,f,k in marks})


def candidates(route,marks):
    # Estimate which waypoints can be replaced by the new interpolation.
    # Position error plus orientation error at a lever length of 120 mm.
    import numpy as np
    residual=[]
    for h in (0,1):
        times=[0]+sorted(k for hand,j,k in marks if j==0 and h==hand)
        for j,k in enumerate(times[1:],1):
            label=marks[h,0,k]
            if label in ('grasp_pose','release_pose'):continue
            if (h,1,k) not in marks:continue
            a=route[times[j-1],h]
            if j+1==len(times):pred=a
            else:
                b=route[times[j+1],h]
                f=(k-times[j-1])/(times[j+1]-times[j-1])
                pred=(1-f)*a+f*b
                qa,qb=a[3:7],b[3:7]
                if qa@qb<0:qb=-qb
                angle=np.arccos(np.clip(qa@qb,-1.,1.))
                if angle>1e-7:pred[3:7]=(np.sin((1-f)*angle)*qa+np.sin(f*angle)*qb)/np.sin(angle)
            v=route[k,h]
            d=np.linalg.norm(v[:3]-pred[:3])
            rot=.24*np.sqrt(1.-min(1.,abs(v[3:7]@pred[3:7]))**2)
            residual.append((float(np.hypot(d,rot)),h,k,label))
    return sorted(residual)


def reduce_points(route,marks):
    current=marks.copy()
    dropped=[]
    for _ in range(min(6,max(1,size(marks)//4))):
        options=candidates(route,current)
        if not options:break
        err,h,k,label=options[0]
        if dropped and err>.035:break
        for j in (0,1):del current[h,j,k]
        dropped.append((h,k,label,round(1000*err,3)))
    assert dropped and size(current)==size(marks)-len(dropped)
    return dropped


def run(info,arms):
    _,t,s,name,count,owner=info
    a,row,raw,w,route,marks=source(info,arms)
    order=reduce_points(route,marks)
    rec=dict(t=t,seed=s,recipe=name,source=owner,source_hash=a['source_hash'],budget=count,
             order=order,trials=[])
    for num in dict.fromkeys([len(order),1]):
        reduced=marks.copy()
        for h,k,_,_ in order[:num]:
            for j in (0,1):del reduced[h,j,k]
        y=se.interp(route,reduced)
        cmd,_=se.arm183.project(arms,raw[0],y[1:],pad=0.)
        result,tr,_=se.sim.replay(t,s,row,cmd,0,w)
        assert result['error']<=1e-5
        stable=bool(result['ok'] and result['stable'])
        rec['trials'].append(dict(cut=num,n=result['n'],ok=bool(result['ok']),stable=stable,
                                   error=result['error'],sha=se.digest(cmd)))
        if stable:
            rec.update(points=se.describe(route,reduced))
            break
    return rec


def worker(args):
    global np
    import numpy as np
    import arm183,rebuild
    from scipy.spatial.transform import Rotation,Slerp
    from sim_cpu79 import prepare_physics
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and os.environ.get('VK_DRIVER_FILES')=='/dev/null'
    os.nice(10)
    base.np=se.np=single.np=np
    se.sim,se.arm183,se.Rotation,se.Slerp=rebuild,arm183,Rotation,Slerp
    prepare_physics()
    rebuild.init()
    arms=arm183.load(se.H/'x185/kinematics.npz')
    errors=0
    for scene in se.read(OUT/'scenes.json')[args.lane::args.jobs]:
        path=OUT/'trial'/f'{scene[1]}-{scene[2]}.json'
        if path.exists():continue
        try:
            with open(os.devnull,'w') as log,contextlib.redirect_stdout(log):
                rec=run(scene,arms)
            se.save(path,rec)
            print(path.name,rec['trials'][-1]['stable'],flush=True)
        except Exception:
            errors+=1
            traceback.print_exc()
    return bool(errors)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=20)
    p.add_argument('--lane',type=int)
    args=p.parse_args()
    assert __debug__ and 1<=args.jobs<=24
    if args.lane is not None:
        try:os._exit(int(worker(args)))
        except BaseException:
            traceback.print_exc()
            os._exit(1)
    from cpu import AP,B,cfg
    scenes=panel()
    if (OUT/'scenes.json').exists():assert se.read(OUT/'scenes.json')==list(map(list,scenes))
    else:se.save(OUT/'scenes.json',scenes)
    print('fixed',len(scenes),flush=True)
    env=dict(cfg,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    procs=[subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),*sys.argv[1:],'--lane',str(i)],
                            cwd=B/'rpent',env=env)for i in range(args.jobs)]
    sys.exit(int(any([p.wait() for p in procs])))


if __name__=='__main__':main()
