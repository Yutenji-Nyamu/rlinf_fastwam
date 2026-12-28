"""Forward native EE path requests from CPU preview to the parent GPU controller.

Only the parent owns the solver. Native RT2 left/right_plan_path(last_qpos=...)
accepts the CPU simulator's joint state and transforms the supplied EE target.
No graphics, device selection, policy input, or joint solver in the CPU process.
"""
from base64 import b64encode,b64decode
import json
import numpy as np

def pack(a):
    a=np.ascontiguousarray(a)
    return [a.dtype.str,list(a.shape),b64encode(a.tobytes()).decode('ascii')]

def unpack(s):
    dtype,shape,data=s
    assert np.dtype(dtype).kind=='f'
    return np.frombuffer(b64decode(data),dtype).reshape(shape)

def child(task,pipe,stream):
    def bind(side):
        robot=task.robot
        def request(target):
            q=getattr(robot,side+'_entity').get_qpos()
            print(json.dumps(dict(plan185=side,q=pack(q),target=pack(target))),file=pipe,flush=True)
            r=json.loads(stream.readline())
            return {k:unpack(v) if k in ('position','velocity') else v for k,v in r.items()}
        setattr(robot,side+'_plan_path',request)
    for arm in ('left','right'):bind(arm)

def parent(task):
    if hasattr(task,'_ee185'):return
    robot=task.robot
    cache=task._ee185={}
    def bind(side):
        original=getattr(robot,side+'_plan_path')
        def predict(target, constraint_pose=None, use_point_cloud=False, use_attach=False,last_qpos=None):
            if constraint_pose is not None or use_point_cloud or use_attach:
                return original(target,constraint_pose,use_point_cloud,use_attach,last_qpos)
            q=getattr(robot,side+'_entity').get_qpos() if last_qpos is None else last_qpos
            key=(side,q.dtype.str,q.tobytes(),target.dtype.str,target.tobytes())
            if key not in cache:
                r=original(target,last_qpos=q)
                # Keep detached arrays. No borrowed views from the solver.
                cache[key]={k:np.asarray(v).copy() if k in ('position','velocity') else v for k,v in r.items()}
            return cache[key]
        setattr(robot,side+'_plan_path',predict)
    for arm in ('left','right'):bind(arm)

def response(task,line,proc):
    while True:
        info=json.loads(line)
        if 'plan185' not in info:return info
        arm=info['plan185']
        assert arm in ('left','right')
        r=getattr(task.robot,arm+'_plan_path')(unpack(info['target']).copy(),last_qpos=unpack(info['q']).copy())
        data={k:pack(v) if k in ('position','velocity') else v for k,v in r.items()}
        print(json.dumps(data,allow_nan=False),file=proc.stdin,flush=True)
        import select
        if not select.select([proc.stdout],[],[],300)[0]:raise TimeoutError('CPU EE feedback')
        line=proc.stdout.readline()
        if not line:raise RuntimeError('CPU EE worker exited')
