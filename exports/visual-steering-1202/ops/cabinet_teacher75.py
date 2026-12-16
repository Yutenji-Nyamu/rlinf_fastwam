"""Correct an on-policy placement prefix while preserving the physical camera record."""
import hashlib,json,os,sys
from pathlib import Path
import numpy as np
from cabinet_experiment import BANK,TASK,read,save
from size_runtime import EVALUATION
from cabinet_release75 import change,action_plan
from cabinet_judge75 import placement

def avoid(base,start):
    # Same left wrist detour that passed native contact ablations. Keep right arm intact.
    points=[start,[-.27,1.55,1.50,-1.51,-.02,start[-1]],[-.64,1.55,1.50,-1.46,-.02,start[-1]],base[31,:6]]
    out=base.copy()
    for j,joint in enumerate(zip(*points)):
        out[:32,j]=np.interp(np.arange(1,33),[0,12,20,32],joint)
    extra=np.repeat(out[-1:],10,axis=0)
    extra[:,6]=np.minimum(1.,extra[:,6]+.06*np.arange(1,11))
    return np.vstack([out,extra])

def correct(seed,out,opt):
    from size_eval_episode import make_env,points,_camera_meta
    from robots.robotwin.recovery_capture import capture_before,record_step
    from size_screened_reset import setup_context
    from size_solver_cache import enable
    from cabinet_slots import touched
    enable()
    bank=read(BANK)
    src=EVALUATION/f"cabinet-{opt['arm']}-cabinet-train-origin192-v1/formal/A/seed-{seed}"
    meta=read(src/'initial.json')
    result=read(src/'result.json')
    assert not result['native_success'] and result['language_protocol']==bank['sha256']
    entry=bank['by_seed'][str(seed)]
    assert meta['goal']==entry['text'] and entry['episode_info']['{a}']=='left'
    cut=opt['prefix'];kind=opt['kind']
    original=action_plan(src)
    with np.load(src/'scorer.npz')as f:ref=f['step_xyz_tcp_grip_qpos']
    with setup_context(bank,seed,True):
        env=make_env(TASK,'demo_clean',seed,os.environ['ROBOTWIN_ASSETS_PATH'],700)
        env.reset(env_idx=[0],env_seeds=[seed])
    sub=env._sub_env(0);task=sub.task
    try:
        assert task.get_info()==entry['episode_info'] and env._episode_status(sub)['actual_seed']==seed
        origin=np.asarray(meta['xyz'])
        assert abs(points(task)-origin).max()<1.e-5
        env.set_task_language(meta['goal'])
        camera=_camera_meta(env._get_camera(sub,'head'))
        contacts=touched(task,[task.object,task.cabinet])
        flags=dict(task_name=TASK,task_config='demo_clean',seed=seed,original_instruction=meta['goal'],instruction=meta['goal'],arm='left')
        err=0.;check=hashlib.sha256();img=[]
        anchors={c['start']:c for c in map(json.loads,(src/'chunks.jsonl').read_bytes().splitlines())}
        def step(i,cmd,phase):
            obs=capture_before(env,sub,camera)
            if i<cut and i in anchors:
                with np.load(src/f'input-{i:04d}.npz')as f:
                    for k,v in [('head',f['head']),('left_wrist',f['wrists'][0]),('right_wrist',f['wrists'][1])]:
                        img.append(float(np.mean(abs(obs[k].astype('f')-v))))
            task.take_action(cmd.astype(np.float64),action_type='qpos')
            after=env._robot_state(sub)
            # Preserve raw proposals separately. Match SizeTeacher's applied-target labels.
            label=cmd if phase=='prefix_replay' else after['qpos_target14']
            record_step(out/'native_steps',dict(flags,phase=phase,stage=kind),i,obs,label,after,env._episode_status(sub))
            return after
        for i,cmd in enumerate(original[:cut]):
            st=step(i,cmd,'prefix_replay');check.update(cmd.tobytes())
            row=np.r_[points(task).ravel(),st['left_tcp_pose'][:3],st['right_tcp_pose'][:3],st['left_gripper'],st['right_gripper'],st['qpos_target14']]
            err=max(err,float(abs(row-ref[i,1:]).max()))
        assert err<1e-5 and not task.eval_success and task.take_action_cnt==cut
        xyz=points(task).copy()
        assert contacts()[0,0]==3
        if kind=='align':
            prev=max(t for t in anchors if t<cut)
            with np.load(src/f'input-{prev:04d}.npz')as f:remaining=f['actions'][cut-prev:]
            assert placement(xyz[0],xyz[1],st['left_tcp_pose'][:3],origin,st['left_gripper'],True,remaining)=='align'
            with np.load(src/f'input-{cut:04d}.npz')as f:base=f['actions']
            cmds=avoid(base,task.robot.get_left_arm_real_jointState()[:6])
        else:
            assert kind in ('carry','release')
            cmds=change(original,cut,(kind,opt['rate'],opt['delay']))[cut:cut+145]
        for i,cmd in enumerate(cmds,cut):
            step(i,cmd,'teacher')
            if task.eval_success:break
        assert task.eval_success and task.take_action_cnt<=700
        stop=int(task.take_action_cnt)
        np.save(out/'issued_teacher.npy',cmds[:stop-cut])
        save(out/'success.json',dict(seed=seed,prefix=cut,stop=stop,native_success=True,trigger=[cut,kind],
            object=entry['episode_info']['{A}'],goal=meta['goal'],handoff=xyz.tolist(),origin=meta['xyz'],
            drawer_at_entry=float(origin[1,1]-xyz[1,1]),options=opt,action_sha256=check.hexdigest(),max_state_error=err,
            input_max_mae=max(img),checkpoint=opt['arm'],cohort=bank['sha256'],
            stages=[dict(stage='center',skill=kind,arm='left',start=cut,stop=stop)]))
    finally:env.offload(clear_cache=True)

def pending_capture(dest,opt):
    # The front queue may catch up with another teacher that is recording the
    # exact same trial. Join only this attempt. No model/physics calls are changed.
    import time,shutil
    if dest.parents[2].name!='iteration75':return False
    other=dest.parents[3]/'teacher-prefetch76'/opt['iteration']/dest.parent.name/dest.name
    if not (other/'options.json').exists() or read(other/'options.json')!=opt:return False
    while (other/'run.log').exists():
        if (other/'success.json').exists():
            trace=read(other/'success.json')
            assert trace['seed']==opt['seed'] and trace['options']==opt and trace['native_success']
            assert trace['max_state_error']<1e-5
            shutil.copytree(other/'native_steps',dest/'native_steps',copy_function=os.link)
            for f in ['entry.json','stages.json','success.json']:
                if (other/f).is_file():os.link(other/f,dest/f)
            print('Reused identical teacher trial',opt['seed'])
            return True
        if (other/'failed.json').exists():
            raise RuntimeError('StageFailure in identical teacher run: '+read(other/'failed.json')['reason'][-280:])
        if time.time()-(other/'run.log').stat().st_mtime>300:break
        time.sleep(1)
    return False

if __name__=='__main__':
    dest=Path(sys.argv[1])
    opt=read(dest/'options.json')
    if pending_capture(dest,opt):sys.exit(0)
    if opt['iteration']=='placement75':correct(opt['seed'],dest,opt)
    else:
        from cabinet_regrasp_teacher import replay
        replay(opt['seed'],dest,opt)
