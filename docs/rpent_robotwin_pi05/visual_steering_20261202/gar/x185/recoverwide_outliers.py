"""Inspect the actual RoboTwin substeps behind the largest accepted changes, CPU-only."""
from pathlib import Path
import os,sys,subprocess,contextlib,traceback
from unittest.mock import patch
from collections import defaultdict
import numpy as np
from recoverwide import H,D,pack,load,read,save,digest
CASES=[(0,53),(2,221),(3,337),(4,56),(2,106),(1,112),(2,41),(4,1077)]

def one(r,edge,arms,fk):
    import arm183
    from xpolicy import decode
    from recoverwide_check import encoder
    from recoverwide_action import aligned
    k=r['key'];s=r['seed'];t=r['t'];cut=r['cut'];n=r['n']
    src=D/'candidate'/(k+'.npz');path=D/'candidate'/(k+'-plans.npz')
    if not src.exists():src=D/'frames'/k/'execution.npz';path=src.parent/'plans.npz'
    buf=load(src);a=buf['act'];q=buf['q'];ee=buf['ee']
    assert r['control']==digest(a)
    plans=load(path)if len(ee)else {}
    row=pack.sim.bank(t)['by_seed'][str(s)]
    measure=defaultdict(list)
    make=pack.sim.make
    def capture(*args,**kw):
        obj=make(*args,**kw);task=obj.task
        orig=task.robot.set_arm_joints
        def observe(position,velocity,arm_tag):
            measure[task.take_action_cnt-1,arm_tag].append(np.asarray(position).copy())
            return orig(position,velocity,arm_tag)
        task.robot.set_arm_joints=observe
        return obj
    with patch.object(pack.sim,'make',capture):
        actual,out=pack.replay(t,s,row,ee,a[len(ee):],plans,validate=buf)
    assert out['ok']and out['stable']and out['error']<1e-5
    state,target=aligned(r,buf,fk,encoder())
    control,ik=arm183.project(arms,q[cut].astype(float),decode(target).reshape(-1,2,8),pad=0.)
    assert digest(control)==read(D/'issued'/(k+'.json'))['binary']['control']
    d=abs(control.reshape(-1,2,7)[:,:,:6]-a[cut:].reshape(-1,2,7)[:,:,:6])
    where=np.unravel_index(d.argmax(),d.shape)
    peak=cut+int(where[0]);hand=int(where[1]);joint=int(where[2])
    earlier=np.flatnonzero(d.max(axis=(1,2))>.1)
    rec=dict(t=t,seed=s,key=k,cut=cut,n=n,control=r['control'],replay=out,
             ik_joint_diff_rad=float(d.max()),ik_at=peak,ik_side=hand,ik_joint=joint,
             ik_first_diff_over_point1=cut+int(earlier[0])if len(earlier)else None,
             issued=a[peak,7*hand:7*hand+6].tolist(),solved=control[peak-cut,7*hand:7*hand+6].tolist(),
             ik_residual_mm=float(ik[peak-cut,hand,0]*1000),events={})
    for name,j,b in [('join',cut,int(edge['translation_mm']['hand'])),('ik',peak,hand)]+[(k2,e['at'],e['hand'])for k2,e in edge.items() if k2 in ('translation_mm','rotation_deg','max_joint_rad')]:
        start=q[j,7*b:7*b+6];end=a[j,7*b:7*b+6]
        cmds=measure[j,('left','right')[b]]
        if not len(cmds):
            rec['events'][name]=dict(at=j,arm=b,substeps=0);continue
        chain=np.vstack([start,*cmds])
        tip=np.stack([arms[b].fk(v,pad=0.)[:3]for v in chain])
        target=float(np.linalg.norm(arms[b].fk(end,pad=0.)[:3]-tip[0])*1000)
        actual_step=float(np.linalg.norm(actual['w'][j+1,-2+b]-actual['w'][j,-2+b])*1000)
        rec['events'][name]=dict(at=j,arm=b,substeps=len(cmds),goal_mm=target,measured_tcp_mm=actual_step,
            peak_joint_rad=float(np.max(abs(np.diff(chain,axis=0)))),max_segment_mm=float(np.max(np.linalg.norm(np.diff(tip,axis=0),axis=1))*1000),
            post_error_mm=float(np.linalg.norm(arms[b].fk(end,pad=0.)[:3]-tip[-1])*1000))
    return rec
def worker(rank,n):
    import xdata,arm183
    os.nice(18);pack.init();fk=xdata.FK();arms=arm183.load(xdata.KIN)
    rows=read(D/'frozen.json')['items'];edges=read(D/'edges.json')['new']['items']
    for t,s in CASES[rank::n]:
        dest=D/'outliers'/f'{t}-{s}.json'
        if dest.exists():continue
        r,= [x for x in rows if x['t']==t and x['seed']==s]
        e,= [x for x in edges if x['t']==t and x['seed']==s]
        with open(os.devnull,'w')as stream,contextlib.redirect_stdout(stream):rec=one(r,e,arms,fk)
        save(dest,rec);print(r['key'],flush=True)
def main(n=2):
    from cpu import AP,B,cfg
    assert not cfg['CUDA_VISIBLE_DEVICES']and cfg['VK_DRIVER_FILES']=='/dev/null'
    (D/'outliers').mkdir(exist_ok=True)
    ps=[]
    for i in range(n):
        with (D/f'outliers-{i}.log').open('ab')as stream:
            ps.append(subprocess.Popen([AP,'-Bu',Path(__file__).resolve(),str(i),str(n)],cwd=B/'rpent',
                env=dict(cfg,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                stdin=subprocess.DEVNULL,stdout=stream,stderr=stream))
    print('workers',[p.pid for p in ps],flush=True)
    print('exit',[p.wait()for p in ps],flush=True)
    items=[read(D/'outliers'/f'{t}-{s}.json')for t,s in CASES]
    save(D/'outliers.json',dict(items=items))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:worker(*map(int,sys.argv[1:]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:main()
