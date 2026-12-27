"""Measure both kinematic chains from the reset robot; execute training commands for diagnostics."""
from rtcase import *
from world182 import init
from variant182 import Arm

def run(base,episodes,out):
    init()
    b=bank()
    out.mkdir(parents=True,exist_ok=True)
    for seed in episodes:
        ep=cpu_scene(b,seed)
        try:
            arms=[Arm(ep.task.robot,s) for s in SIDES]
            kin={str(i)+'_'+k:getattr(arm,k) for i,arm in enumerate(arms)
                 for k in ('axes','anchors','q0','lo','hi','tip')}
            k=[a.fk(a.q0)for a in arms]
            assert np.allclose(k,state(ep.task)[1],atol=1e-5)
            np.savez(out/(str(seed)+'-kin.npz'),**kin)
            raw=base/(str(seed)+'-targets.npy')
            if not raw.is_file():continue
            q=np.load(raw,allow_pickle=False)
            def measured():
                ee,tc=state(ep.task)
                return np.column_stack((tc,ep.task.robot.get_normal_real_gripper_val()))
            poses=[measured()];traces=[report(ep.task,ep)]
            for a in q:
                ep.task.take_action(a.astype(float),action_type='qpos')
                poses.append(measured());traces.append(report(ep.task,ep))
                if ep.task.eval_success:break
            n=len(poses)-1
            for _ in range(200):ep.task.scene.step()
            result=dict(seed=seed,role='expert_diagnostic',n=n,success=bool(ep.task.eval_success),stable=bool(ep.task.check_success()))
            print(result)
            np.savez_compressed(out/(str(seed)+'-reference.npz'),q=q[:n],tcp=np.stack(poses),diagnostic=np.stack(traces))
            (out/(str(seed)+'-reference.json')).write_text(json.dumps(result))
        finally:released(ep)
if __name__=='__main__':
    try:
        run(Path(sys.argv[1]),[int(x) for x in sys.argv[3:]],Path(sys.argv[2]))
        sys.stdout.flush();os._exit(0)
    except BaseException:
        traceback.print_exc();sys.stderr.flush();os._exit(1)
