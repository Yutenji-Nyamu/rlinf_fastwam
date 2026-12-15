"""Recover a held item at the last physical state before the issued release."""
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import numpy as np
from size_runtime import AP, B, EVALUATION, environment
from cabinet_experiment import BANK, TASK, read, save

from cabinet_recenter_audit import WORK,BASE,CASES as CANDIDATES
from cabinet_recenter_slots import wants_release

def replay(seed, output, options):
    from size_eval_episode import make_env, points, _camera_meta
    from robots.robotwin.recovery_capture import capture_before, record_step
    from size_screened_reset import setup_context
    from size_solver_cache import enable
    from size_dev_teacher import SizeTeacher, StageFailure
    from cabinet_slots import touched, OPEN_TRAVEL_M
    from robotwin.envs.utils import ArmTag
    enable()
    src = BASE / f'seed-{seed}'
    initial, result = read(src/'initial.json'), read(src/'result.json')
    bank = read(BANK)
    entry = bank['by_seed'][str(seed)]
    assert not result['native_success'] and result['language_protocol'] == bank['sha256']
    assert initial['goal'] == entry['text'] and initial['checkpoint'] == str(B.parents[1]/'models/cabinet-clean-192/regrasp50k-best')
    assert initial['limit'] == 700 and entry['episode_info']['{a}'] == 'left'
    with np.load(src/'scorer.npz') as d:
        expected = d['step_xyz_tcp_grip_qpos']
    ctx = setup_context(bank, seed, True)
    with ctx:
        env = make_env(TASK, 'demo_clean', seed, os.environ['ROBOTWIN_ASSETS_PATH'], 700)
        env.reset(env_idx=[0], env_seeds=[seed])
    sub = env._sub_env(0)
    task = sub.task
    try:
        assert env._episode_status(sub)['actual_seed'] == seed
        assert task.get_info() == entry['episode_info']
        env.set_task_language(initial['goal'])
        camera = _camera_meta(env._get_camera(sub, 'head'))
        origin = np.asarray(initial['xyz'])
        assert np.max(np.abs(points(task)-origin)) < 1e-5
        contacts = touched(task, [task.object,task.cabinet])
        alert=read(WORK/'triggers.json')[str(seed)]
        prefix=alert['prefix']
        anchors={row['start']:row for row in map(json.loads,(src/'chunks.jsonl').read_text().splitlines())}
        diff=[]
        flags = dict(phase='prefix_replay',task_name=TASK,task_config='demo_clean',seed=seed,
                     original_instruction=initial['goal'],instruction=initial['goal'],arm='left')
        state = lambda: env._robot_state(sub)
        travel = lambda: float(origin[1,1]-points(task)[1,1])
        hasher = hashlib.sha256()
        max_error = 0.
        earlier=sorted(output.parent.glob('try-*/entry.json'))
        prior=read(earlier[0]) if earlier else None
        if prior:
            assert prior['prefix']==prefix and prior['seed']==seed and prior['cohort']==bank['sha256']
        for t in range(prefix):
            if not prior:before = capture_before(env,sub,camera)
            if t in anchors:
                start=t
                with np.load(src/f'input-{t:04d}.npz') as d:
                    actions=d['actions'].copy()
                    for k,ref in [('head',d['head']),('left_wrist',d['wrists'][0]),('right_wrist',d['wrists'][1])]:
                        if not prior:diff.append(float(abs(before[k].astype('f')-ref).mean()))
            action=actions[t-start]
            hasher.update(action.tobytes())
            task.take_action(action.astype(np.float64),action_type='qpos')
            after=state()
            xyz=points(task)
            row=np.r_[xyz.ravel(),after['left_tcp_pose'][:3],after['right_tcp_pose'][:3],after['left_gripper'],
                      after['right_gripper'],after['qpos_target14']]
            max_error=max(max_error,float(np.max(np.abs(row-expected[t,1:]))))
            if not prior:record_step(output/'native_steps',flags,t,before,action,after,env._episode_status(sub))
        assert task.take_action_cnt==prefix and not task.eval_success and max_error<1e-5
        assert start==alert["start"] and anchors[start]["route"]==["task"]
        assert wants_release(xyz[0],xyz[1],after["left_tcp_pose"][:3],origin,after["left_gripper"],
                             contacts()[0,0]==3,actions[prefix-start:])
        if prior:
            assert prior['action_sha256']==hasher.hexdigest() and np.max(abs(xyz-prior['handoff']))<1.e-5
            root=output/'native_steps'
            root.mkdir(exist_ok=True)
            (root/'prefix_replay').symlink_to((earlier[0].parent/'native_steps/prefix_replay').resolve())
            diff=[prior['input_max_mae']]
        info=dict(seed=seed,prefix=prefix,trigger=[prefix,"recenter"],input_max_mae=max(diff),object=entry['episode_info']['{A}'],
                  goal=initial['goal'],origin=initial['xyz'],handoff=points(task).tolist(),
                  drawer_at_entry=travel(),max_state_error=max_error,action_sha256=hasher.hexdigest(),
                  options=options,checkpoint='slot1-50k+regrasp-46500',cohort=bank['sha256'])
        print('entry',info,flush=True)
        save(output/'entry.json',info)
        teacher=SizeTeacher(env,sub,camera,initial,output)
        teacher.start=prefix
        task.need_plan=True
        stages=[]
        def run(name,arm,method,*args,**kw):
            if task.eval_success:return
            start=int(task.take_action_cnt)
            task.plan_success=True
            teacher.active=dict(flags,phase='teacher',arm=arm,stage=method,block=name,
                                source_xyz=None,target_xyz=None,skill=name)
            command=getattr(task,method)(*args,arm_tag=ArmTag(arm),**kw)
            if not command[1]:raise StageFailure(f'No path at {name}')
            teacher.execute_official(command)
            record=dict(stage=name,arm=arm,start=start,stop=int(task.take_action_cnt),xyz=points(task).tolist(),
                        grip=float(state()[arm+'_gripper']),bits=int(contacts()[0,0]),travel=travel())
            stages.append(record)
            collisions(name)
            print(name,record['stop'],record['bits'],record['grip'],np.round(record['xyz'][0],4),round(travel(),4),flush=True)
            save(output/'stages.json',stages)
        def collisions(name):
            hits=[]
            for contact in task.scene.get_contacts():
                a,b=[k.entity.name for k in contact.bodies]
                impact=sum(float(np.linalg.norm(x.impulse)) for x in contact.points)
                if impact>1.e-5:hits.append((a,b,round(impact,4)))
            print("pairs",name,hits[:18],flush=True)
        collisions('entry')
        if options.get("hold"):
            run("secure","left","close_gripper")
        if options.get("clear",0):
            run("clear","left","move_by_displacement",z=options["clear"])
        # Aim at the drawer in the current object frame. Right grip and drawer stay intact.
        def correct(name,height):
            delta=points(task)[1]-points(task)[0]
            if contacts()[0,0]!=3:raise StageFailure("lost before "+name)
            run(name,"left","move_by_displacement",x=float(delta[0]),y=float(delta[1]),z=float(delta[2]+height))
        if options.get('yaw'):
            import transforms3d as tf
            current=np.array(task.robot.get_left_ee_pose())
            rot=tf.quaternions.quat2mat(current[3:])
            bias=points(task)[0]-current[:3]
            yaw=float(np.arctan2(rot[0,2],rot[1,2]))
            def reachable():
                for dx,dy in ([(-.016,-.028),(-.024,-.020),(0.,-.025)] if options.get('detour') else [(0.,0.),(-.022,-.012),(-.034,.02)]):
                    for angle in [yaw,yaw+.14,yaw-.14,-.45,.45,-.86,.86,-1.35,1.35,0.,-.2,.2]:
                        turn=tf.axangles.axangle2mat([0,0,1],angle)
                        target=points(task)[1]+np.array([dx,dy,options.get('hover',.093)])
                        goal=np.r_[target-turn@bias,tf.quaternions.mat2quat(turn@rot)]
                        motion=task.robot.left_plan_path(goal.tolist())
                        if motion['status']=='Success':
                            print('route',round(angle,2),goal.tolist(),flush=True)
                            return goal
                raise StageFailure('No reachable pose around drawer')
            if options.get("detour"):
                # Step towards the open front of the drawer before crossing the cabinet edge.
                shift=points(task)[1]-points(task)[0]
                run("clear_edge","left","move_by_displacement",y=float(shift[1]-.090),x=-.027,z=.008)
                if contacts()[0,0]!=3:raise StageFailure('lost leaving edge')
            goal=reachable()
            run("center","left","move_to_pose",target_pose=goal.tolist())
        else:
            correct("center",options.get("hover",.145))
        if not task.eval_success:
            delta=points(task)[0]-points(task)[1]
            if not options.get('yaw') or max(abs(delta[:2]))>=.044 or delta[2]>.117:
                correct("lower",options.get("release",.065))
        if not task.eval_success:
            if travel()<OPEN_TRAVEL_M or max(abs(points(task)[1,:2]-points(task)[0,:2]))>=.05:raise StageFailure("outside drawer")
            run("release","left","open_gripper")
        if not (task.eval_success and task.check_success()):raise StageFailure('No native placement success')
        info.update(native_success=True,stop=int(task.take_action_cnt),stages=stages)
        save(output/'success.json',info)
        print('SUCCESS',seed,info['stop'])
    except BaseException:
        print('failure',task.take_action_cnt,task.object.get_pose(),points(task)[1],task.robot.get_left_ee_pose(),flush=True)
        raise
    finally:
        env.offload(clear_cache=True)


def child_env(card):
    env=environment(card)
    env["PYTHONPATH"]+=os.pathsep+str(B/"ops")
    return env

def launch(seed,card,options):
    assert seed in CANDIDATES and card in (5,6)
    path=WORK/f'seed-{seed}'
    if (path/'chosen.json').exists():return 'success'
    out=path/f'try-{time.time_ns()}'
    out.mkdir(parents=True)
    save(out/'options.json',options)
    print('start',seed,card,out.name,flush=True)
    try:
        with (out/'run.log').open('w')as f:
            proc=subprocess.run([AP,'-uB',__file__,'case',str(seed),str(out)],cwd=B/'rpent',
                                env=child_env(card),timeout=1500,stdout=f,stderr=subprocess.STDOUT)
        if proc.returncode==0 and (out/'success.json').is_file():
            save(path/'chosen.json',dict(directory=out.name,seed=seed))
            return 'success'
        return (out/'run.log').read_text(errors='replace').strip().splitlines()[-1][:220]
    except Exception as ex:
        return str(ex)[:210]


def batch(request):
    def worker(card, cases):
        for k, opts in cases:
            result=launch(k,opts.pop("card",card),opts)
            print(time.ctime(),k,result,flush=True)
    with ThreadPoolExecutor(max_workers=4)as pool:
        tasks=[pool.submit(worker,5+j%2,list(request.items())[j::4])for j in range(4)]
        for job in tasks:job.result()


if __name__=='__main__':
    if sys.argv[1]=='case':
        out=Path(sys.argv[3])
        replay(int(sys.argv[2]),out,read(out/'options.json'))
    else:
        batch({int(k):v for k,v in read(Path(sys.argv[2])).items()} if len(sys.argv)>2
              else {k:{} for k in CANDIDATES})
