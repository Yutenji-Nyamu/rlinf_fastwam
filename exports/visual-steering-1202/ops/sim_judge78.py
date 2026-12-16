"""Drawer fast-rejection test. Same physical ticks and exact final predicate as the environment."""
import hashlib,os,json,sys,time
from pathlib import Path
import numpy as np
from cabinet_release75 import api,action_plan

def test(sim,seed,out):
    src=sim['EVALUATION']/f'cabinet-placement75-route-only-44500-cabinet-train-origin192-v1/formal/A/seed-{seed}'
    actions=action_plan(src)
    steps=np.load(src/'scorer.npz')['step_xyz_tcp_grip_qpos']
    expected=sim['read'](src/'result.json')['native_success']
    results=[]
    for mode in (['paired','old','new']if seed%2 else ['paired','new','old']):
        ep=sim['restore'](seed);task=ep.task
        orig=task.check_success
        op=task.robot.is_left_gripper_open if task.arm_tag=='left' else task.robot.is_right_gripper_open
        n=skipped=0
        old_t=fast_t=0
        answers=bytearray()
        def fast():
            nonlocal skipped
            if not op():
                skipped+=1
                return False
            p=task.object.get_pose().p
            if not (.007<p[2]-task.origin_z<.12):
                skipped+=1
                return False
            target=task.cabinet.get_functional_point(0)
            return np.all(abs(p[:2]-target[:2])<np.array([.05,.05]))
        def checked():
            nonlocal n,old_t,fast_t
            n+=1
            if mode=='paired':
                if n%2:
                    t=time.perf_counter();b=fast();mid=time.perf_counter();a=orig();stop=time.perf_counter()
                    fast_t+=mid-t;old_t+=stop-mid
                else:
                    t=time.perf_counter();a=orig();mid=time.perf_counter();b=fast();stop=time.perf_counter()
                    old_t+=mid-t;fast_t+=stop-mid
                assert bool(a)==bool(b),(seed,n)
            else:
                a=orig()if mode=='old'else fast()
            answers.append(int(a))
            return a
        task.check_success=checked
        worst=0.;start=time.monotonic();actual=[]
        for i,cmd in enumerate(actions):
            task.take_action(cmd.astype(np.float64),action_type='qpos')
            actual.append(sim['points'](task).ravel().copy())
            if task.eval_success:break
        elapsed=time.monotonic()-start
        assert len(actual)==len(actions)==len(steps) and bool(task.eval_success)==expected and n>0
        worst=float(abs(steps[:,1:7]-np.stack(actual)).max())
        assert worst<1e-5,worst
        digest=hashlib.sha256(bytes(answers)+np.stack(actual).tobytes()).hexdigest()
        if results:assert digest==results[0]['digest']
        row=dict(seed=seed,mode=mode,steps=len(actions),won=expected,calls=n,skipped=skipped,
                 max_error=worst,digest=digest,elapsed=elapsed,old_s=old_t,new_s=fast_t)
        results.append(row)
        print('GATE',row,flush=True)
        (out/f'judge-{seed}.json').write_text(json.dumps(results,indent=2))
        task.check_success=orig
        ep.env.offload(clear_cache=True)
if __name__=='__main__':
    sim=api()
    test(sim,int(sys.argv[2]),Path(sys.argv[1])/'accel78')
    os._exit(0)
