"""Replay the handoff exactly, then sparse semantic interpolation or executed-target control."""
import os,sys,json,gc,contextlib,io
from pathlib import Path
import numpy as np
from route142_labels import interpolate
from cabinet_preview75 import api


def replay(root,sim,key,job,mode):
    with np.load(root/'recovery142'/'tapes'/f'{key}.npz') as h:
        rec=json.loads(str(h['meta']))
        q=h['commands']
        view=h['sensors']
    cut=job['cut']
    inputs=view[cut,-14:]
    ep=sim['restore'](rec['seed'])
    task=ep.task
    touch=sim['touched'](task,[task.object,task.cabinet])
    for cmd in q[:cut]:task.take_action(cmd.copy(),action_type='qpos')
    assert abs(sim['points'](task).ravel()-view[cut,:6]).max()<1e-5
    teacher=q[cut:]
    if mode=='issued':
        out=teacher
    elif mode=='executed':
        out=view[cut+1:,-14:].astype('f').astype(float)
    else:
        out=interpolate(inputs,teacher,job['route'],mode)
    delta=np.zeros(28)
    first=None
    for cmd in out:
        task.take_action(cmd.copy(),action_type='qpos')
        if mode=='issued':
            o=ep.env._robot_state(ep.sub)
            now=np.r_[sim['points'](task).ravel(),o['left_tcp_pose'][:3],o['right_tcp_pose'][:3],
                      o['left_gripper'],o['right_gripper'],o['qpos_target14']]
            delta=np.maximum(delta,abs(now-view[task.take_action_cnt]))
            if first is None and delta.max()>1e-5:first=task.take_action_cnt
        if task.eval_success:break
    result=dict(success=bool(task.eval_success),n=int(task.take_action_cnt-cut),
                command_error=round(float(abs(teacher-out).max()),6))
    for _ in range(200):
        task.robot.set_gripper(1.,'left')
        task.scene.step()
    result.update(inside=bool(task.check_success()),bits=int(touch()[0,0]))
    if mode=='issued':result.update(channels=delta.tolist(),first=first)
    return result


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    sim=api()
    tasks=json.loads(sys.argv[4])
    for id in list(tasks)[int(sys.argv[2])::int(sys.argv[3])]:
        k,mode=id.split(':')
        with contextlib.redirect_stdout(io.StringIO()):
            item=replay(Path(sys.argv[1]),sim,k,tasks[id],mode)
        print('C141 '+json.dumps([id,item]),flush=True)
        gc.collect()
    os._exit(0)
