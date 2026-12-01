"""Exercise the step cache with the installed task and reward control flow on CPU."""
import argparse
import ast
from copy import deepcopy
from itertools import combinations, product
import json
from pathlib import Path
from typing import Any, List, Tuple

from step_cache import set_train_step_cache


class Geometry:
    def __init__(self, n):
        self.inside = [0] * n
        self.calls = 0
        self.open = False
        self.home = False

    def _check_env_success(self, env_idx):
        return True

    def is_all_gripper_open(self, query):
        return float(self.open)

    def all_robot_back_to_origin(self, query):
        return float(self.home)

    def is_A_on_B_bottom(self, query):
        self.calls += 1
        i = int(query["label_A"][-1])
        return float(bool(self.inside[query["env_idx"]] & (1 << i)))


def load_class(file, name, imports):
    node = next(n for n in ast.parse(file.read_text()).body if isinstance(n, ast.ClassDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(file), "exec"), imports)
    return imports[name]


def run(manager_cls, task_cls, cache, stage, opened, home, masks):
    manager = manager_cls(len(masks[0]))
    task = object.__new__(task_cls)
    task.reward_manager = manager
    task.run_reward()
    task.get_score()
    parser = manager.func_parser
    parser.open, parser.home = opened, home
    manager.score_completed_count[:] = [stage] * len(masks[0])
    set_train_step_cache(manager, cache)
    result = []
    for mask in masks:
        parser.inside = mask
        manager.step()
        reward = manager.get_reward()
        result.append((list(reward), list(manager.get_score(reward)), manager.score_completed_count.copy()))
    return result, parser.calls


def check(manager_file, task_file):
    manager = load_class(manager_file, "RewardManager", dict(Any=Any, List=List, Tuple=Tuple, Func_Parser=Geometry,
                                                              safe_deepcopy_keep_callable=deepcopy))
    task = load_class(task_file, "PutBottlesIntoDustbinCommon", dict(combinations=combinations, RewardManager=manager))
    # A reused manager must disable and reenable the cache without stacking wrappers.
    shared = manager(1)
    shared.func_parser = Geometry(1)
    shared.func_parser.inside = [1]
    q = dict(env_idx=0,label_A="bottle0",label_B="dustbin",min_z_gap=0.,max_z_gap=0.1)
    def repeat_query():
        return [shared.func_parser.is_A_on_B_bottom(q) for _ in range(2)]
    shared.step = repeat_query
    transitions = [False, True, True, False, True]
    calls = []
    for enabled in transitions:
        before = shared.func_parser.calls
        assert set_train_step_cache(shared, enabled) == enabled
        assert shared.step() == [1.,1.]
        calls.append(shared.func_parser.calls-before)
    assert calls == [2,1,1,2,1]
    single = [0, 0]
    for stage, mask, opened, home in product(range(4), range(16), (False, True), (False, True)):
        for sequence in ([[mask]], [[mask, 15-mask], [15-mask, mask]]):
            vanilla, n = run(manager, task, False, stage, opened, home, sequence)
            cached, m = run(manager, task, True, stage, opened, home, sequence)
            assert vanilla == cached
            if len(sequence) == 1:
                single[0] += n
                single[1] += m
    return dict(single_env_cases=256, two_env_two_step_cases=256, native_calls=single[0],
                cached_calls=single[1], mode_switch_calls=calls)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manager", type=Path)
    cli.add_argument("task", type=Path)
    args = cli.parse_args()
    print(json.dumps(check(args.manager, args.task)))
