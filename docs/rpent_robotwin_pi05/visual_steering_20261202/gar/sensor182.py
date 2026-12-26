"""Replay a direct action tape in isolation to measure the actual finger encoders.
Dynamics, success flags and object traces are used for offline reproducibility checks only.
"""
from world182 import A,M,read,write,init,close,np,os,sys,time
import traceback,gc,resource
sys.path[:0]=[str(M/'round181visual'),str(M),str(M.parent/'eval174ext')]
from vision181 import rootof,key
def single(sim,case,folder):
    from vision110 import finger_joints
    from fast156 import PlannerCache
    dst=folder/(key(case)+'.npz')
    if dst.is_file():return
    with np.load(rootof(case)/'executed142.npz')as prior:
        actions=prior['issued14'].astype(float)
        xyz=prior['object_xyz']
        tcp=prior['left_tcp_xyz']
    ep=sim['restore'](case['seed'])
    try:
        task=ep.task;planner=PlannerCache();planner.apply(task)
        width=[finger_joints(task.robot)]
        error=0
        for j,q in enumerate(actions):
            task.take_action(q.copy(),action_type='qpos')
            error=max(error,float(np.max(abs(sim['points'](task)[0]-xyz[j]))),
                float(np.max(abs(task.robot.get_left_tcp_pose()[:3]-tcp[j]))))
            width.append(finger_joints(task.robot))
        assert error<1e-5 and bool(task.eval_success)==case['direct'],(error,len(width),case)
        tmp=dst.with_suffix('.new.npz')
        np.savez_compressed(tmp,controls=actions[:,:7],fingers=np.array(width),error=error)
        tmp.replace(dst)
        print('checked',key(case),len(actions),error,flush=True)
    finally:close(ep)
def main():
    os.nice(12)
    resource.setrlimit(resource.RLIMIT_CORE,(0,resource.getrlimit(resource.RLIMIT_CORE)[1]))
    sim=init()
    data=read(M/'round181visual/scan.json')
    assert len(data)==768
    folder=A/'encoders'
    folder.mkdir(exist_ok=True)
    # Run difficult cases first for prompt review, then all negative controls.
    data.sort(key=lambda d:(d['direct'],not d['official'],d['seed']))
    part,total=map(int,sys.argv[1:3])
    for i,case in enumerate(data[part::total]):
        single(sim,case,folder)
        if not i%6:gc.collect()
if __name__=='__main__':
    try:main();os._exit(0)
    except Exception:traceback.print_exc();os._exit(1)
