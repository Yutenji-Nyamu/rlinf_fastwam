"""Count repeated bottle-in-bin tests in RoboDojo reward control flow with fixed Boolean states."""
import argparse
import ast
from copy import deepcopy
from itertools import combinations, product
import json
from pathlib import Path
from typing import Any, List, Tuple


class Predicates:
    def __init__(self, n):
        self.calls = []
        self.evaluations = []
        self.cache = {}

    def _check_env_success(self, env_idx):
        return True

    def is_all_gripper_open(self, args):
        return float(self.open)

    def all_robot_back_to_origin(self, args):
        return float(self.home)

    def is_A_on_B_bottom(self, args):
        key = tuple(sorted(args.items()))
        label = args["label_A"]
        self.calls.append(label)
        if self.use_cache and key in self.cache:
            return self.cache[key]
        value = float(label in self.in_bin)
        self.evaluations.append(label)
        self.cache[key] = value
        return value


def read_class(path, name, namespace):
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def compare(manager_type, task_type, reached, inside, open_, home):
    counts = []
    for cached in (False, True):
        manager = manager_type(1)
        task = object.__new__(task_type)
        task.reward_manager = manager
        task.run_reward()
        task.get_score()
        manager.score_completed_count[0] = reached
        parser = manager.func_parser
        parser.open, parser.home, parser.use_cache = open_, home, cached
        parser.in_bin = {f"bottle{i}" for i in inside}
        manager.step([0])
        reward = manager.get_reward()
        score = manager.get_score(reward)
        summary = (reward[0], score[0], manager.score_completed_count[0], list(parser.calls))
        if cached:
            assert baseline == summary
            assert len(parser.evaluations) == len(set(parser.calls))
        else:
            baseline = summary
        counts.append(len(parser.evaluations))
    return dict(stage_before=reached, inside=inside, grippers_open=open_, arms_home=home,
                calls=counts[0], with_step_cache=counts[1], order=baseline[3],
                stage_after=baseline[2], reward=baseline[0], score=baseline[1])


def replay(manager, task):
    common = dict(Any=Any, List=List, Tuple=Tuple, Func_Parser=Predicates, safe_deepcopy_keep_callable=deepcopy)
    manager_type = read_class(manager, "RewardManager", common)
    task_type = read_class(task, "PutBottlesIntoDustbinCommon", dict(combinations=combinations, RewardManager=manager_type))
    cases = []
    for stage, mask, open_, home in product(range(4), range(16), (False, True), (False, True)):
        inside = [i for i in range(4) if mask & 1 << i]
        cases.append(compare(manager_type, task_type, stage, inside, open_, home))
    by_stage = []
    for stage in range(4):
        rows = [r for r in cases if r["stage_before"]==stage]
        by_stage.append(dict(next_bottle=stage+1, states=len(rows), calls=sum(r["calls"] for r in rows),
                             with_step_cache=sum(r["with_step_cache"] for r in rows)))
    examples = [r for r in cases if (r["stage_before"],r["inside"],r["arms_home"]) in (
                    (2,[0,1],False),(2,[0,1,2],False),(3,[0,1,2,3],True))]
    return dict(states=len(cases), outputs_and_query_orders_matched=len(cases), by_stage=by_stage,
                calls=sum(r["calls"] for r in cases), with_step_cache=sum(r["with_step_cache"] for r in cases), examples=examples)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manager", type=Path)
    cli.add_argument("task", type=Path)
    cli.add_argument("--geometry", type=Path, help="Optional deployed training geometry adapter")
    cli.add_argument("--config", nargs="*", type=Path, default=[])
    args=cli.parse_args()
    result=replay(args.manager,args.task)
    if args.geometry:
        fns={n.name:n for n in ast.parse(args.geometry.read_text()).body if isinstance(n,ast.FunctionDef)}
        geometries=ast.unparse(fns["reuse_bottom"])
        original=ast.unparse(fns["static_box_reader"])
        result["deployed_geometry"]=dict(
            static_box_store="boxes[key]" in original and "get_instance_bbox_vertices" in original,
            pose_reads="get_instance_pose" in geometries, shape_projection="project(" in geometries,
            recomputes_contains=".contains(" in geometries,
            configurations=[{k:r.get(k) for k in ("gpu","cache_static_bottle_boxes","bottle_geometry")}
                            for r in (json.loads(p.read_bytes()) for p in args.config)])
    print(json.dumps(result))
