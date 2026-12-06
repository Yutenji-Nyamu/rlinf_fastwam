"""Check the installed, unmodified stamp expert on the same scene and replay prefix."""
import json
import os
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
SEED = 100049


def main():
    import numpy as np
    from robots.robotwin.env_server import make_env

    plan = json.loads((BASE / 'collection-queue.json').read_bytes())
    policy = Path(plan['output']) / 'stamp_seal' / f'seed-{SEED}' / 'policy'
    actions = np.load(policy / 'executed-policy-actions.npy', allow_pickle=False)
    rows = [json.loads(line) for line in (policy / 'native_steps/policy/steps.jsonl').read_text().splitlines()]
    template = json.loads((BASE / 'inference/agent_monitor_smoke_argv.json').read_bytes())
    config = template[template.index('--task-config') + 1]
    env = make_env('stamp_seal', config, SEED, os.environ['ROBOTWIN_ASSETS_PATH'], 10000)
    result = dict(task='stamp_seal', seed=SEED, config=config, training_example=False, model_calls=0, controls=[])
    receipt = BASE / 'results/stamp-native-control-100049-1206.json'
    try:
        for prefix in (0, 64):
            _, info = env.reset(env_idx=[0], env_seeds=[SEED])
            if info['episode_status']['actual_seed'] != SEED:
                raise RuntimeError('Exact replay seed changed')
            if prefix:
                env.chunk_step(actions[:prefix], action_type='qpos')
            sub = env._sub_env(0)
            with sub.lock:
                task = sub.task
                with np.load(policy/'native_steps/policy'/rows[prefix]['arrays'], allow_pickle=False) as frame:
                    recorded = json.loads(frame['scene_points_json'].tobytes())['seal']['pose_wxyz']
                pose = task.seal.get_pose()
                xyz_delta = float(np.linalg.norm(np.asarray(pose.p) - recorded[:3]))
                quat_delta = float(min(np.linalg.norm(np.asarray(pose.q) - recorded[3:]),
                                       np.linalg.norm(np.asarray(pose.q) + recorded[3:])))
                row = dict(prefix=prefix, initial_seal_xyz_difference_mm=1000*xyz_delta,
                           initial_seal_quaternion_difference=quat_delta)
                if xyz_delta < .001 and quat_delta < .01:
                    task.play_once()
                    row.update(plan_success=bool(task.plan_success), success=bool(task.check_success()),
                               target_minus_seal_xy_mm=((task.target.get_pose().p[:2]-task.seal.get_pose().p[:2])*1000).tolist(),
                               right_gripper_open=bool(task.robot.is_right_gripper_open()))
                result['controls'].append(row)
                receipt.write_text(json.dumps(result,indent=2))
                print(json.dumps(row),flush=True)
    finally:
        env.offload(clear_cache=True)


if __name__=='__main__':
    if sys.argv[1:] == ['--run']:
        main()
    else:
        runtime=json.loads((BASE/'inference-environment.json').read_bytes())
        assert runtime['CUDA_VISIBLE_DEVICES']=='5'
        process_env={**os.environ,**runtime,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
        os.chdir(BASE/'rpent')
        os.execve(sys.executable,[sys.executable,'-Bu',str(BASE/'ops/check_native_stamp_control.py'),'--run'],process_env)
