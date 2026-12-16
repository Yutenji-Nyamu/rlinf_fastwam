"""Continue real drawer task-expert failures from the next policy boundary."""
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

WORK = B / 'size-ranking-1207/cabinet-priority/regrasp-v1'
BASE = EVALUATION / 'cabinet-slot1-final-cabinet-train-origin192-v1/formal/A'
CANDIDATES = (877, 964, 1008, 1242, 1176, 929, 1681, 1895)


def top_contacts(actor, dz=0., tilt=0.):
    """Index the narrow horizontal extent for an overhead grip, leaving the body untouched."""
    from copy import copy
    m=actor.get_pose().to_transformation_matrix()[:3,:3]
    cfg=actor.config
    scale=np.asarray(cfg["scale"])
    center=np.asarray(cfg["center"])*scale
    up=np.array([0.,0.,1.])
    size=np.asarray(cfg["extents"])*scale
    flat=[i for i in range(3) if abs(m[2,i])<.4]
    if not flat:raise ValueError("No stable top face")
    narrow=min(flat,key=lambda i:size[i])
    side=m[:,narrow].copy()
    side[2]=0.
    side/=np.linalg.norm(side)
    if tilt:
        # A hanging bar occludes a top grasp. Approach from the table edge
        # around the axis joining the fingers, keeping the same pinch centre.
        import transforms3d as tf
        up=tf.axangles.axangle2mat(side*np.sign(side[0]),tilt)@up
    data=[]
    for sign in (1,-1):
        mat=np.eye(4)
        mat[:3,:3]=m.T@np.column_stack([np.cross(up,side*sign),up,side*sign])
        mat[:3,3]=(center+dz*(m.T@up))/scale
        data.append(mat.tolist())
    view=copy(actor)
    view.config=dict(cfg,contact_points_pose=data)
    print("top",narrow,size[narrow],center,dz,flush=True)
    return view

def replay(seed, output, options):
    from size_eval_episode import make_env, points, _camera_meta
    from robots.robotwin.recovery_capture import capture_before, record_step
    from size_screened_reset import setup_context
    from size_solver_cache import enable
    from size_dev_teacher import SizeTeacher, StageFailure
    from cabinet_slots import touched, OPEN_TRAVEL_M
    from cabinet_slot1_review import FirstFault
    from robotwin.envs.utils import ArmTag
    enable()
    revision=options.get('iteration')
    src = BASE / f'seed-{seed}'
    if revision:
        assert revision in ('retry75','prevent75') and options['arm'] in ('recenter-best','fixed73-recenter-44500','recenter-final')
        src = EVALUATION/f"cabinet-{options['arm']}-cabinet-train-origin192-v1/formal/A/seed-{seed}"
    initial, result = read(src/'initial.json'), read(src/'result.json')
    bank = read(BANK)
    entry = bank['by_seed'][str(seed)]
    assert not result['native_success'] and result['language_protocol'] == bank['sha256']
    assert initial['goal'] == entry['text']
    if not revision:assert initial['checkpoint'] == read(WORK.parent/'slot1-selected.json')['parents']['task']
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
        watch = FirstFault(origin[0])
        prefix = int(options.get('prefix', 200 if seed in (929,1681,1895) else 50))
        if revision:
            routes={c["start"]:c["route"] for c in map(json.loads,(src/'chunks.jsonl').read_bytes().splitlines())}
            if revision=='retry75':
                assert routes[prefix]==['regrasp','task'] and routes[prefix-50]==['regrasp','task']
            else:
                assert prefix==options['forecast']['cut'] and options['forecast']['max_error']<1.e-5
                assert options['forecast']['seed']==seed and options['forecast']['tag']==options['arm']
        else:assert prefix in (50,200)
        imgerr=[]
        flags = dict(phase='prefix_replay',task_name=TASK,task_config='demo_clean',seed=seed,
                     original_instruction=initial['goal'],instruction=initial['goal'],arm='left')
        state = lambda: env._robot_state(sub)
        travel = lambda: float(origin[1,1]-points(task)[1,1])
        hasher = hashlib.sha256()
        max_error = 0.
        for t in range(prefix):
            before = capture_before(env,sub,camera)
            if t%50 == 0:
                with np.load(src/f'input-{t:04d}.npz') as d:
                    actions=d['actions'].copy()
                    for k,v in [('head',d['head']),('left_wrist',d['wrists'][0]),('right_wrist',d['wrists'][1])]:
                        imgerr.append(float(np.mean(abs(before[k].astype('f')-v))))
                        if not revision:assert np.array_equal(before[k],v)
            action=actions[t%50]
            hasher.update(action.tobytes())
            task.take_action(action.astype(np.float64),action_type='qpos')
            after=state()
            xyz=points(task)
            row=np.r_[xyz.ravel(),after['left_tcp_pose'][:3],after['right_tcp_pose'][:3],after['left_gripper'],
                      after['right_gripper'],after['qpos_target14']]
            max_error=max(max_error,float(np.max(np.abs(row-expected[t,1:]))))
            watch.update(t+1,xyz[0],xyz[1],after['left_tcp_pose'][:3],after['left_gripper'],contacts()[0,0]==3)
            record_step(output/'native_steps',flags,t,before,action,after,env._episode_status(sub))
        assert task.take_action_cnt==prefix and not task.eval_success and max_error<1e-5
        if not revision:
            assert watch.alert and watch.alert[1] in ('pushed','empty_lift') and (watch.alert[0]+49)//50*50 == prefix
            with np.load(src/f'input-{prefix:04d}.npz') as f:
                before=capture_before(env,sub,camera)
                assert all(np.array_equal(before[k],v) for k,v in (
                    ('head',f['head']),('left_wrist',f['wrists'][0]),('right_wrist',f['wrists'][1])))
        elif revision=='retry75':
            assert watch.alert and watch.alert[1] in ('pushed','empty_lift')
            assert xyz[0,2]>=origin[0,2]-.10
        info=dict(seed=seed,prefix=prefix,trigger=[prefix,revision] if revision else watch.alert,
                  input_max_mae=max(imgerr),object=entry['episode_info']['{A}'],
                  goal=initial['goal'],origin=initial['xyz'],handoff=points(task).tolist(),
                  drawer_at_entry=travel(),max_state_error=max_error,action_sha256=hasher.hexdigest(),
                  options=options,checkpoint=options.get('arm','slot1-final-50000'),cohort=bank['sha256'])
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
            print(name,record['stop'],record['bits'],record['grip'],np.round(record['xyz'][0],4),round(travel(),4),flush=True)
            save(output/'stages.json',stages)
        print('contacts',list(i for i,_ in task.object.iter_contact_points('list')),task.object.get_pose(),flush=True)
        if state()['left_gripper']<.98:
            run('release','left','open_gripper')
        retreat=options.get('retreat',.1 if prefix==50 else 0.)
        if retreat:
            run('withdraw','left','move_by_displacement',z=retreat)
        if options.get('home'):
            run('home','left','back_to_origin')
        def open_drawer():
            run('handle','right','grasp_actor',task.cabinet,pre_grasp_dis=.05)
            for _ in range(4):
                run('pull','right','move_by_displacement',y=-.04)
        if options.get("settle") and travel()<OPEN_TRAVEL_M:
            # Do independent useful work while a sliding or rolling item settles.
            open_drawer()
        opts=dict(pre_grasp_dis=options.get('pre',.10),grasp_dis=options.get('depth',0.))
        if 'contact' in options:opts['contact_point_id']=[options['contact']]
        target=top_contacts(task.object,options.get("dz",0.),options.get("tilt",0.)) if options.get("top") else task.object
        run('regrasp','left','grasp_actor',target,**opts)
        if not contacts()[0,0]:raise StageFailure('Empty grip after grasp')
        if options.get("clear"):
            if options.get("tilt"):
                run("clear_bar","left","move_by_displacement",y=-.115,z=.028)
                run("away","left","move_by_displacement",x=-.18,z=.025)
            else:
                run("clear_bar","left","move_by_displacement",x=-.16,y=-.08,z=.045)
            if contacts()[0,0]!=3:raise StageFailure("Lost grasp while clearing drawer bar")
        if travel()<OPEN_TRAVEL_M:
            open_drawer()
        if travel()<OPEN_TRAVEL_M:raise StageFailure('Did not open drawer')
        low=points(task)[0,2]
        run('lift','left','move_by_displacement',z=options.get('lift',.15))
        if points(task)[0,2]-low<.04 or contacts()[0,0]!=3:raise StageFailure('No verified lift')
        info['recover_stop']=int(task.take_action_cnt)
        def carry():
            import transforms3d as tf
            # Preserve the measured hand/object offset and try reachable wrist yaw angles.
            if options.get('lane'):
                gap=np.asarray([-.235,-.17])-points(task)[0,:2]
                run("lane","left","move_by_displacement",x=float(gap[0]),y=float(gap[1]))
                if contacts()[0,0]!=3:raise StageFailure("Lost before entry")
            current=np.array(task.robot.get_left_ee_pose())
            rot=tf.quaternions.quat2mat(current[3:])
            bias=points(task)[0]-current[:3]
            target=points(task)[1].copy()
            target[1]+=options.get('front',0.)
            yaw=float(np.arctan2(rot[0,2],rot[1,2]))
            for angle in ([yaw,yaw+.14,yaw-.14] if options.get("align") else [])+[0,-.45,.45,-.86,.86,-1.35,1.35]:
                turn=tf.axangles.axangle2mat([0,0,1],angle)
                goal=np.r_[target-turn@bias,tf.quaternions.mat2quat(turn@rot)]
                goal[2]+=options.get("hover",.115)
                if task.robot.left_plan_path(goal.tolist())['status']!='Success':continue
                print("hover",angle,goal.tolist(),flush=True)
                run("above","left","move_to_pose",target_pose=goal.tolist())
                break
            else:raise StageFailure("No reachable hover pose")
            delta=points(task)[1]-points(task)[0]
            if contacts()[0,0]!=3:raise StageFailure("Lost on carry")
            run("lower","left","move_by_displacement",x=float(delta[0]),y=float(delta[1]),z=float(delta[2]+options.get("release",.065)))
            if np.max(np.abs(points(task)[0,:2]-points(task)[1,:2]))>.05:
                raise StageFailure("Off-centre after approach")
            run("place","left","open_gripper")
        if options.get("carry"):
            carry()
        else:
            try:
                run('place','left','place_actor',task.object,target_pose=task.cabinet.get_functional_point(0),
                    pre_dis=options.get('place_pre',.13),dis=options.get('place_dis',.10))
            except StageFailure:
                if int(task.take_action_cnt)!=info['recover_stop']:raise
                task.plan_success=True
                carry()
        if not (task.eval_success and task.check_success()):raise StageFailure('No native placement success')
        info.update(native_success=True,stop=int(task.take_action_cnt),stages=stages)
        save(output/'success.json',info)
        print('SUCCESS',seed,info['stop'])
    except BaseException:
        print('failure',task.take_action_cnt,task.object.get_pose(),points(task)[1],task.robot.get_left_ee_pose(),flush=True)
        raise
    finally:
        env.offload(clear_cache=True)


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
                                env=environment(card),timeout=1500,stdout=f,stderr=subprocess.STDOUT)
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
              else {k:{} for k in (929,877,1681,1242,1895,964,1008,1176)})
