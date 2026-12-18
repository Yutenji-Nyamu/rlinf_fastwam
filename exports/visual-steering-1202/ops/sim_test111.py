"""Exercise the real staged TE or TG controller without graphics or a live policy."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np


def real_episode(src, route, fast, target):
    import sim_four91 as runner
    sys.path.insert(0,str(src))
    import sim_trial_twin as trial
    assert Path(trial.__file__).resolve().parent == src.resolve()
    bindings = []
    def verify(robot):
        name = robot.set_gripper.__module__
        assert (name == 'sim_control110') == fast, name
        bindings.append(name)
    if route == 'TE':
        import sim_cpu79 as cpu
        cpu.shared_api()
        from cabinet_release75 import api
        sim = api()
        ep = sim['restore'](0)
        task = ep.task
        counts, _ = trial.instrument(task, 'TE', 'pool', False)
        verify(task.robot)
        digest = sha256()
        with np.load(trial.SRC/'seed-0/input-0000.npz') as tape:
            commands = tape['actions']
        assert commands.shape == (50,14)
        for action in commands:
            task.take_action(action.astype(np.float64), action_type='qpos')
            for side in (task.robot.left_entity, task.robot.right_entity):
                digest.update(side.get_qpos().tobytes())
                digest.update(side.get_qvel().tobytes())
            digest.update(sim['points'](task).tobytes())
            digest.update(bytes([int(task.eval_success)]))
        assert counts['score_checks'] == counts['physics_ticks'] > 0
        row = dict(actions=len(commands),ticks=counts['physics_ticks'],digest=digest.hexdigest())
    else:
        import sim_tg79 as tg
        import sim_twin94_cpu as checks
        scope = tg.setup(None)
        tg.install(scope)
        tg.barrier = SimpleNamespace(wait=lambda timeout: None)
        before = trial.instrument
        def verify_worker(task,*args):
            result = before(task,*args)
            verify(task.robot)
            return result
        trial.instrument = verify_worker
        checks.replay_ticks(target,runner.HOME,scope,'archive',0,0,False)
        result = json.loads((target/'step.json').read_bytes())
        assert not result['diff'] and result['check'] == result['physics_ticks'] == 500
        row = dict(actions=result['steps'],ticks=result['check'],digest=(target/'ticks.sha256').read_text())
    assert len(bindings) == 1
    return dict(route=route,fast=fast,driver=bindings[0],**row)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('route', choices=('TE','TG'))
    parser.add_argument('--original-gripper', action='store_true')
    opt = parser.parse_args()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert os.environ['VK_DRIVER_FILES'] == '/dev/null'
    import sim_four91 as runner
    sys.path.insert(0,str(runner.SRC))
    fast = not opt.original_gripper
    with TemporaryDirectory(prefix='pair111-', dir='/dev/shm') as tmp:
        src = runner.stage_twin(Path(tmp),fast_gripper=fast)
        result = real_episode(src,opt.route,fast,Path(tmp)/'trial')
        print('RESULT',json.dumps(result),flush=True)


if __name__=='__main__':
    main()
