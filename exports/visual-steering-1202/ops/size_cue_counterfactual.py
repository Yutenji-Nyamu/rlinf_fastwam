"""Compare original vs delivered cues from the same saved state, weights, noise and batch width."""
import json
import os
from pathlib import Path
import sys

from size_runtime import AP, B, EVALUATION, OUT, environment, setting


DEST = OUT / "base-cue-counterfactual"
FORMAL = EVALUATION / "base/formal/B"
NAMES = ("large", "middle", "small")


def read(path):
    return json.loads(path.read_bytes())


def check_text_inputs():
    from openpi.models.pi0_config import Pi0Config
    from openpi.models.tokenizer import PaligemmaTokenizer
    config=Pi0Config(pi05=True,action_horizon=50,discrete_state_input=True)
    tokenizer=PaligemmaTokenizer(config.max_token_len)._tokenizer
    lengths=[]
    for path in sorted(FORMAL.glob("seed-*/interventions.json")):
        for decision in read(path):
            if not decision["delivered"]:
                continue
            t=decision["step"]
            with (path.parent/"chunks.jsonl").open() as stream:
                chunk=next(c for line in stream if (c:=json.loads(line))["start"]==t)
            if chunk["instruction"]!=decision["instruction"]:
                raise ValueError("Delivered text differs from the policy request")
            cleaned=chunk["instruction"].strip().replace("_"," ").replace("\n"," ")
            # Pi0.5 appends discrete state after this prefix and truncates on the right.
            lengths.append(len(tokenizer.encode(f"Task: {cleaned}, State:",add_bos=True)))
    receipt=dict(requests=len(lengths),model_token_limit=config.max_token_len,min_tokens_through_text=min(lengths),
                 max_tokens_through_text=max(lengths),text_cut_by_limit=sum(n>config.max_token_len for n in lengths))
    (DEST/"text-inputs.json").write_text(json.dumps(receipt,indent=2))
    print(receipt,flush=True)


def predict(fixed_source=False):
    import numpy as np
    from batched_pi05 import BatchedPi05, REQUEST_KEY
    cases = read(OUT/"size-96-a-only-review.json")["cases"]
    results = []
    confirmed = next(r for r in cases if r["first_cue"] is not None)
    config = read(FORMAL/f'seed-{confirmed["seed"]}'/"initial.json")
    policy = BatchedPi05(Path(config["checkpoint"]), Path(setting("--pi05-rlinf-repo")), 0, 1, 0, DEST/"batches.jsonl")
    try:
        for case in cases:
            seed, step = case["seed"], case["first_cue"]
            if step is None:
                continue
            if fixed_source:
                repair=case["corrections"][0]["named_source_test"]
                if repair["decision"]!="replaced_with_named_mask":
                    continue
            folder = FORMAL / f"seed-{seed}"
            chunks = [json.loads(line) for line in (folder/"chunks.jsonl").read_bytes().splitlines()]
            call, chunk = next((i, c) for i, c in enumerate(chunks, 1) if c["start"] == step)
            predictions = {}
            with np.load(folder/f"input-{step:04}.npz") as data:
                def sample(head, instruction):
                    obs = dict(main_images=head[None], wrist_images=data["wrists"][None],
                               extra_view_images=None, states=data["state"][None], task_descriptions=[instruction])
                    obs[REQUEST_KEY] = dict(task=config["task"], seed=seed, call=call, noise_seed=chunk["noise_seed"])
                    return policy.predict(obs)["action"]
                if fixed_source:
                    from robots.robotwin.visual_guidance import render_guidance
                    guidance=chunk["guidance"]
                    if not np.array_equal(render_guidance(data["head"],guidance),data["model_head"]):
                        raise ValueError("Recorded overlay differs from the deployed renderer")
                    for point in guidance["event_points"]:
                        if point["kind"]=="source":
                            point["uv"]=repair["point"]
                    corrected=render_guidance(data["head"],guidance)
                    np.savez(DEST/f"fixed-{seed}.npz",fixed=sample(corrected,chunk["instruction"]))
                    results.append(dict(seed=seed,step=step,uv=repair["point"]))
                    continue
                predictions["plain"] = sample(data["head"], config["goal"])
                predictions["guided"] = sample(data["model_head"], chunk["instruction"])
                repeat = sample(data["head"], config["goal"])
                difference = np.abs(predictions["plain"] - predictions["guided"])
                results.append(dict(seed=seed, step=step, plain_repeat_max=float(np.max(np.abs(repeat-predictions["plain"]))),
                                    max_action_difference=float(difference.max()),
                                    guided_vs_recorded_max=float(np.max(np.abs(predictions["guided"] - data["actions"])))))
                np.savez(DEST/f"seed-{seed}.npz", **predictions)
        log="fixed-source-prediction.json" if fixed_source else "prediction.json"
        (DEST/log).write_text(json.dumps(results, indent=2))
        print("paired action chunks",len(results),flush=True)
    finally:
        policy.close()


def physics(seed, fixed_source=False):
    import numpy as np
    from robots.robotwin.env_server import make_env
    from size_dev_recovery import source_data
    from size_eval_episode import points
    case = next(r for r in read(OUT/"size-96-a-only-review.json")["cases"] if r["seed"]==seed)
    first = case["corrections"][0]
    step = case["first_cue"]
    initial, logged, actions = source_data(FORMAL/f"seed-{seed}")
    branches = {}
    i = NAMES.index(first["commanded"])
    arm = first["arm"]
    variants=("fixed",) if fixed_source else ("plain","guided")
    action_file=DEST/(f"fixed-{seed}.npz" if fixed_source else f"seed-{seed}.npz")
    for variant in variants:
        env = make_env(initial["task"], "demo_clean", seed, os.environ["ROBOTWIN_ASSETS_PATH"], 1200)
        try:
            env.reset(env_idx=[0], env_seeds=[seed])
            sub = env._sub_env(0)
            task = sub.task
            if env._episode_status(sub)["actual_seed"] != seed:
                raise RuntimeError("Different reset seed")
            env.set_task_language(initial["goal"])
            for act in actions[:step]:
                task.take_action(act.astype(np.float64), action_type="qpos")
            xyz = points(task)
            start = env._robot_state(sub)
            dr = float(np.max(np.linalg.norm(xyz - logged[step-1, 1:10].reshape(3,3), axis=1)))
            dq = float(np.max(np.abs(start["qpos_target14"] - logged[step-1,18:32])))
            rec = dict(start_max_block_error_m=dr, start_max_qpos_error=dq, step=step)
            branches[variant] = rec
            if task.take_action_cnt != step or task.eval_success or dr > .005 or dq > .005:
                rec["status"] = "replay_mismatch"
                continue
            with np.load(action_file) as data:
                planned = data[variant]
            distances, elevations = [], []
            correct_lift = False
            for act in planned:
                task.take_action(act.astype(np.float64), action_type="qpos")
                state = env._robot_state(sub)
                pos = points(task)[i]
                distance = float(np.linalg.norm(pos-state[f"{arm}_tcp_pose"][:3]))
                distances.append(distance)
                elevations.append(float(pos[2]-xyz[i,2]))
                correct_lift |= distance < .075 and elevations[-1] > .025 and state[f"{arm}_gripper"] <= .5
                if task.eval_success:
                    break
            rec.update(status="scored", steps=len(distances), min_hand_distance_cm=round(100*min(distances),2),
                       max_rise_cm=round(100*max(elevations),2), target_lift=bool(correct_lift),
                       native_success=bool(task.eval_success))
        finally:
            env.offload(clear_cache=True)
    output=f"fixed-physical-{seed}.json" if fixed_source else f"physical-{seed}.json"
    (DEST/output).write_text(json.dumps(branches, indent=2))
    print(seed, branches, flush=True)


if __name__ == "__main__":
    mode, *rest = sys.argv[1:]
    if mode == "launch":
        card, mode, *rest = rest
        exe = setting("--pi05-python") if mode in ("predict","predict-fixed","text") else AP
        env = environment(int(card))
        if mode=="text":
            env["CUDA_VISIBLE_DEVICES"]=""
        DEST.mkdir(exist_ok=True)
        script=Path(__file__).resolve()
        os.chdir(B/"rpent")
        os.execve(exe, [exe, "-Bu", str(script), mode, *rest], env)
    elif mode=="text":
        check_text_inputs()
    elif mode in ("predict","predict-fixed"):
        predict(fixed_source=mode=="predict-fixed")
    elif mode in ("physics","physics-fixed"):
        physics(int(rest[0]),fixed_source=mode=="physics-fixed")
