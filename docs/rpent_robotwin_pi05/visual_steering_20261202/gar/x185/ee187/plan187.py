"""Real bimanual, fixed-input planner probe. One private AP process per variant."""
import sys,inspect,time,json,hashlib,os
from pathlib import Path
from check187 import guard,load_pair,DIR
import numpy as np

def hash_row(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        v=np.ascontiguousarray(a)
        if v.dtype.hasobject:raise ValueError('opaque planner output')
        h.update(repr((v.shape,v.dtype.str)).encode())
        h.update(v.tobytes())
    return h.hexdigest()

def test(ep,states,commands,label,warm,begin):
    import torch
    task=ep.task
    task.actor_pose=True
    task._update_render=lambda:None
    robot=task.robot
    assert not robot.communication_flag
    task.take_action(commands[0].copy(),action_type='ee')
    torch.cuda.synchronize()
    assert len(commands)>=35 and commands.shape[-1]==16
    rows=[]
    initialized=time.monotonic()
    for i in (0,1,2,3,4,12,24,34):
        for a,side in enumerate(('left','right')):
            solver=getattr(robot,side+'_planner')
            indices=[solver.all_joints.index(j)for j in solver.active_joints_name]
            assert len(indices)==6
            # Replay fixed state for every query, even if an earlier solve has diverged.
            q=getattr(robot,side+'_entity').get_qpos().copy()
            q[:]=0
            q[indices]=states[i,14+6*a:20+6*a]
            target=commands[i,8*a:8*a+7]
            move=getattr(robot,side+'_plan_path')
            output=[]
            for repeat in range(2):
                initial=time.monotonic()
                result=move(target.copy(),last_qpos=q.copy())
                torch.cuda.synchronize()
                dt=time.monotonic()-initial
                output.append(dict(out=hash_row(*(result[k]for k in sorted(result))),seconds=round(dt,6),
                                  status=str(result['status']),length=len(result.get('position',[]))))
            rows.append(dict(step=i+1,side=side,request=hash_row(q,target),
                             equal=output[0]['out']==output[1]['out'],attempts=output))
    doc=dict(task=4,seed=975,variant=label,warm=dict(warm),pairs=len(rows),
             identical=sum(v['equal']for v in rows),startup=initialized-begin,plan=time.monotonic()-initialized,
             reserved_MiB=torch.cuda.max_memory_reserved()/2**20,rows=rows)
    print(label,doc['pairs'],doc['identical'],doc['startup'],doc['plan'],flush=True)
    with (DIR/(label+'-plan.json')).open('x')as f: json.dump(doc,f,separators=(',',':'))
    os._exit(0)

if __name__=='__main__':
    begin=time.monotonic()
    assert guard()==5
    label=sys.argv[1]
    assert label in ('stock','fixed')
    load_pair(label,True)
    sys.path.insert(0,str(DIR.parent))
    import eecheck187
    old=eecheck187.old
    sys.argv=[__file__,'4','975','8','5',str(DIR),label]
    body=inspect.getsource(old.run).split('    ep=make')[0]+"""
    from robotwin.envs.robot import planner
    from defer186 import install
    warm=install(planner)
    ep=make(t,seed,row['episode_info'])
    test(ep,ref,commands,label,warm,begin)
"""
    ctx=dict(vars(old),test=test,begin=begin)
    exec(compile(body,'<compare-187>','exec'),ctx)
    ctx['run']()
