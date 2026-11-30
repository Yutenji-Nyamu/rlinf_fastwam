"""Replay RLinf bootstrap ordering and RoboDojo lane checks on a CPU, using saved SZ1 timings."""
import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace


def function(tree, name):
    return next(node for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name)


def execute(nodes, scope):
    mod = ast.Module(body=nodes, type_ignores=[])
    exec(compile(ast.fix_missing_locations(mod), "<deployed source excerpts>", "exec"), scope)


def compile_replay(env_code, shard_code):
    env = ast.parse(env_code)
    prefetch = function(env, "prefetch_train_bootstrap")
    use = next(node for node in ast.walk(function(env, "_run_interact_once"))
               if isinstance(node, ast.If) and ast.unparse(node.test) == "epoch == 0 and self._prefetched_train_bootstrap is not None")
    scope = {}
    execute([function(ast.parse(shard_code), "parts")], scope)

    def replay(next_is_eval, enable):
        channel = []
        world = [0, "cold"]

        def reset(mode):
            world[0] += 1
            world[1] = mode
            return tuple(world)

        def send(target, skip_stage_ids=None):
            obs = reset("train")
            target.append(obs)
            return obs

        worker = SimpleNamespace(_prefetched_train_bootstrap=None, _bootstrap_and_send_train=send,
                                 smooth_intervene=SimpleNamespace(active_stage_ids=set))
        values = dict(self=worker, epoch=0, rollout_channel=channel)
        if enable:
            execute(prefetch.body, values)
        if next_is_eval:
            reset("eval")
        execute([use], values)
        frame = channel.pop(0)
        assert frame == values["env_outputs"] and not channel
        try:
            scope["parts"](dict(op="step", actions=range(32)), [8] * (4 if world[1] == "train" else 2))
            result = "32 train actions accepted"
        except ValueError as exc:
            result = str(exc)
        return dict(first_frame_matches_live_scene=frame == tuple(world), lane_check=result)
    return replay


def first_wave(receipts, round_number):
    tag = str(round_number - 1)
    if tag not in receipts["tb"]["time/step"]:
        return None
    duration, end = receipts["tb"]["time/step"][tag]
    per_card = []
    for card in receipts["cards"].values():
        waves = [w for w in card["times"] if w["mode"] == "train" and end-duration-2 <= w["time"] <= end+2]
        if len(waves) != 2:
            return None
        first = min(waves, key=lambda x: x["time"])
        per_card.append(round(first["seconds_with_startup"] - first["rollout_seconds"], 2))
    return per_card


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, help="collect.json from the two GPU workers and TensorBoard")
    parser.add_argument("source_snapshot", type=Path, help="systems.json from the deployed runner")
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    data = json.loads(args.receipts.read_bytes())
    snapshot = json.loads(args.source_snapshot.read_bytes())
    env_code = (args.project / "reference/runtime/rlinf/workers/env/env_worker.py").read_text(encoding="utf-8")
    shard_code = (args.project / "process-scaling/settle-planner/site-native_shards.py").read_text(encoding="utf-8")
    runner = dict(snapshot["framework"]["rlinf/runners/embodied_runner.py"])
    assert "if self.overlap_env_bootstrap and _step + 1 < self.max_steps" in runner[535]
    assert "env_bootstrap_handle.wait()" in runner[542] and "self._maybe_eval_and_checkpoint(_step)" in runner[545]
    assert "self.global_step == 2" in snapshot["source"]["training_entry.py"]
    assert "self.eval_env_list[stage_id].reset()" in env_code
    assert "self.mode" in snapshot["source"]["robodojo_env.py"]
    assert 'f"/gpu{self.gpu}.sock"' in snapshot["source"]["robodojo_env.py"]
    assert 'reset_done or msg["mode"]!=mode' in shard_code
    eval_rounds = {entry["round"] for entry in data["evals"]}
    actual_widths = {mode: sorted({len(w["rows"]) for card in data["cards"].values()
                                   for w in card["waves"] if w["mode"] == mode}) for mode in ("train", "eval")}
    assert actual_widths == {"train": [32], "eval": [16]}
    replay = compile_replay(env_code, shard_code)
    cases = []
    for completed in (2, 20, 40, 60, 63):
        eval_due = completed in eval_rounds
        no_guard = replay(eval_due, True)
        with_guard = replay(eval_due, not eval_due)
        assert no_guard["first_frame_matches_live_scene"] == (not eval_due)
        assert with_guard["first_frame_matches_live_scene"]
        assert ("32 train actions accepted" if not eval_due else "Unexpected number of training lanes") == no_guard["lane_check"]
        tag = str(completed - 1)
        actor_entry = data["tb"]["time/actor_training"].get(tag)
        first = first_wave(data, completed + 1)
        ceiling = None
        if not eval_due and first and actor_entry:
            ceiling = round(min(max(first), actor_entry[0]), 2)
        cases.append(dict(after_round=completed, evaluation_recorded=eval_due,
                          update_seconds=round(actor_entry[0], 2) if actor_entry else None,
                          next_first_wave_boot_seconds_per_card=first,
                          ungated=no_guard, skip_eval_boundary=with_guard, eligible_overlap_upper_seconds=ceiling))
    print(json.dumps(dict(rollouts_per_card=actual_widths, cases=cases, fresh_worker=replay(False, False),
                          final_completed_rounds_in_snapshot=[row["step"] for row in data["checkpoint"]]),
                     indent=2))


if __name__ == "__main__":
    main()
