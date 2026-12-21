"""Continue the CPU-only regrasp counterfactual. The input axis is a proposal, not a seed."""
from pathlib import Path
import numpy as np
import json,io,gc,contextlib,os,sys
from prefix114 import sparse_open
from drawer_tools import functions
from chain110 import Carry
from fixed_policy import observe


def finish(sim,ep,q,probe,origin,cal):
    # Apply the three fixed right-hand anchors, translated to this observed drawer.
    task=ep.task
    def now():
        return observe(task,ep.env._robot_state(ep.sub),sim['points'](task),probe())
    ref=np.zeros((193,14))
    ref[[105,118,184],7:13]=np.asarray(cal['right'])
    right=sparse_open(task.robot,now()['xyz'][1,0],cal['ref_x'],ref,3)
    out={}
    start=q[7:].copy()
    for i,b in enumerate(right):
        # A retry can start with a nonzero right hand, unlike step 0 of the demonstration.
        q[7:]=b
        if i<52:
            t=(i+1)/52
            q[7:13]+=start[:6]*(1-t*t*(3-2*t))
        task.take_action(q.copy(),action_type='qpos')
    obs=now()
    out.update(open_mm=round(float((origin[1,1]-obs['xyz'][1,1])*1000),2),
               left_after_open=int(probe()[0,0]))
    if out['open_mm']<125 or out['left_after_open']!=3:
        return out
    try:
        ctrl=Carry(obs,origin,*functions(task.robot))
        for _ in range(min(120,700-task.take_action_cnt)):
            task.take_action(ctrl.step(obs).copy(),action_type='qpos')
            obs=now()
            if task.eval_success:break
        out.update(steps=task.take_action_cnt,success=bool(task.eval_success),
                   offset_mm=(1000*(obs['xyz'][0]-obs['xyz'][1])).round(1).tolist())
    except ValueError as err:
        out.update(stop=str(err))
    return out


def check(folder,sim,one,Arm,cal):
    out={}
    for f in sorted(folder.glob('seed-*/result.json')):
        r=json.loads(f.read_bytes())
        with np.load(f.parent/'scorer.npz') as data:
            z=data['step_xyz_tcp_grip_qpos']
        if r['native_success'] or np.linalg.norm(z[99,1:3]-z[99,7:9])<=.05:continue
        records={}
        for axis in ['table_y','table_x']:
            with contextlib.redirect_stdout(io.StringIO()):
                rec=one(sim,folder,r['seed'],Arm,'prevent_'+axis,finish=finish,cal=cal)
                if rec['mode']=='no_prediction':
                    rec=one(sim,folder,r['seed'],Arm,axis,finish=finish,cal=cal)
            records[axis]={k:rec.get(k) for k in ['cut','error','lifted_mm','after_lift','finish']}
            gc.collect()
        out[r['seed']]=records
    return out


if __name__=='__main__':
    from planner119 import Arm
    from route140_retry import one
    from cabinet_preview75 import api
    from cases140 import run
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    cal=json.loads(Path(__file__).with_name('calibration119.json').read_bytes())
    print('FOLLOW140',json.dumps(check(run(Path(sys.argv[1])),api(),one,Arm,cal)),flush=True)
    os._exit(0)
