"""Test the installed two-arm pot expert from a genuine failed policy grasp."""
import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]


def main(args):
    import numpy as np
    import yaml
    from robots.robotwin.env_server import make_env
    from robotwin.envs.utils import ArmTag
    from robots.robotwin.expert_stages import native_finger_contacts

    plan = json.loads((BASE/'collection-queue.json').read_bytes())
    case = Path(plan['output'])/'lift_pot'/f'seed-{args.seed}'
    policy = case/'policy'
    failure = json.loads((case/'failure-entry.json').read_bytes())
    outcome = json.loads((policy/'collection.json').read_bytes())['policy_status']
    assert outcome['eval_success'] is False and Path(failure['source_run']).resolve() == policy.resolve()
    prefix = failure['prefix_steps']
    actions = np.load(policy/'executed-policy-actions.npy', allow_pickle=False)
    assert 0 < prefix < len(actions)
    rows = [json.loads(line) for line in (policy/'native_steps/policy/steps.jsonl').read_text().splitlines()]
    with np.load(policy/'native_steps/policy'/rows[prefix]['arrays'], allow_pickle=False) as frame:
        recorded_pose = json.loads(frame['scene_points_json'].tobytes())['pot']['pose_wxyz']
        recorded_qpos = frame['qpos_target14'].copy()
    template = json.loads((BASE/'inference/agent_monitor_smoke_argv.json').read_bytes())
    config = template[template.index('--task-config')+1]
    assets = Path(os.environ['ROBOTWIN_ASSETS_PATH'])
    cadence = yaml.safe_load((assets/'task_config'/f'{config}.yml').read_bytes())['save_freq']
    env = make_env('lift_pot',config,args.seed,str(assets),plan['teacher_collection_step_limit'])
    mode='clear-wrong-grasp' if args.clear_grasp else 'native'
    proof = dict(task='lift_pot',seed=args.seed,prefix=prefix,source='installed play_once',model_calls=0,mode=mode,
                 expert_save_freq=cadence,training_example=False)
    try:
        _, info = env.reset(env_idx=[0],env_seeds=[args.seed])
        assert info['episode_status']['actual_seed']==args.seed
        env.chunk_step(actions[:prefix],action_type='qpos')
        sub = env._sub_env(0)
        with sub.lock:
            task = sub.task
            def state():
                return np.asarray(env._robot_state(sub)['qpos_target14']).copy()
            pose = task.pot.get_pose()
            proof.update(start_xyz_difference_mm=float(1000*np.linalg.norm(pose.p-recorded_pose[:3])),
                         start_q_difference=float(min(np.linalg.norm(pose.q-recorded_pose[3:]),
                                                      np.linalg.norm(pose.q+recorded_pose[3:]))),
                         start_state_matches=bool(np.allclose(state(),recorded_qpos,atol=1e-6,rtol=0)),
                         entry_success=bool(task.check_success()))
            if (proof['start_xyz_difference_mm'] < 1 and proof['start_q_difference'] < .01
                    and proof['start_state_matches'] and not proof['entry_success']):
                targets=[]
                arms=('left','right')
                handles={arm:np.asarray(task.pot.get_contact_point(index)[:3]) for index,arm in enumerate(arms)}
                proof['entry_hands']={arm:{**native_finger_contacts(task,'pot',arm),'handle_distance_m':float(
                    np.linalg.norm(np.asarray(getattr(task.robot,'get_'+arm+'_tcp_pose')()[:3])-handles[arm]))}
                    for arm in arms}
                def collect_target(*_):
                    targets.append(state())
                native_move=task.move
                stages=[]
                def traced_move(*actions,**kwargs):
                    start=len(targets)
                    result=native_move(*actions,**kwargs)
                    stages.append(dict(actions=[[move.action for move in moves] for _,moves in actions],
                                       keyframes=len(targets)-start,plan_success=bool(task.plan_success)))
                    return result
                with patch.object(task,'save_freq',cadence), patch.object(task,'_take_picture',collect_target):
                    with patch.object(task,'move',traced_move):
                        if args.clear_grasp:
                            # The native success check tests each TCP against its own handle within 3 cm.
                            # Preserve a hand that already occupies the intended handle.
                            free=[ArmTag(arm) for arm in arms if not (proof['entry_hands'][arm]['holding_contact']
                                  and proof['entry_hands'][arm]['handle_distance_m'] < .03)]
                            if free:
                                task.move(*(task.open_gripper(arm) for arm in free))
                                if task.plan_success:task.move(*(task.back_to_origin(arm) for arm in free))
                        if task.plan_success:task.play_once()
                proof.update(native_success=bool(task.check_success()),plan_success=bool(task.plan_success),
                             keyframes=len(targets),pot_height_m=float(task.pot.get_pose().p[2]),stages=stages)
                if proof['native_success'] and len(targets)>1:
                    # Official demonstrations supervise each image with the next captured drive target.
                    np.save(case/f'official-pot-{mode}-targets-1206.npy',np.stack(targets[1:]),allow_pickle=False)
    finally:
        env.offload(clear_cache=True)
    (BASE/'results'/f'pot-{mode}-control-{args.seed}-1206.json').write_text(json.dumps(proof,indent=2))
    print(json.dumps(proof),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',required=True,type=int)
    parser.add_argument('--gpu',required=True,type=int,choices=(5,6))
    parser.add_argument('--clear-grasp',action='store_true')
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if not args.run:
        runtime=json.loads((BASE/'inference-environment.json').read_bytes())
        if runtime['CUDA_VISIBLE_DEVICES']!=str(args.gpu):
            raise ValueError('Use the physical GPU assigned to the native graphics profile.')
        env={**os.environ,**runtime,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
        os.chdir(BASE/'rpent')
        os.execve(sys.executable,[sys.executable,'-Bu',str(BASE/'ops/recheck_native_pot.py'),'--run',*sys.argv[1:]],env)
    main(args)
