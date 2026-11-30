"""Reuse accepted native Dojo main/config/render setup, replace only its policy loop.

One simulator owns all N environments on its physical GPU. RLinf sends a whole
action chunk, and native take_action_batch advances active environments together.
AF_UNIX lives in a mode-0700 directory with a private authentication key.
"""

import faulthandler
import json
import os
import signal
import sys
import time
import traceback
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "rlinf/envs/robodojo"))
from bottle_progress import BottleProgress
from protocol import layout_pools, replace_invalid_layouts, terminal_arrays


def save(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def image_hwc(obs, names):
    vision = obs.get("vision", {})
    for name in names:
        if name in vision:
            image = vision[name]
            if isinstance(image, dict):
                image = next(image[k] for k in ["color", "rgb"] if k in image)
            image = np.asarray(image)
            if image.shape[0] == 3 and image.shape[-1] != 3:
                image = image.transpose(1, 2, 0)
            if np.issubdtype(image.dtype, np.floating):
                image = (np.clip(image, 0, 1) * 255).astype(np.uint8)
            return image[..., :3].astype(np.uint8, copy=False)
    raise KeyError(f"Native camera missing: {names}")


def invalid_reset_slots(env, n):
    """Native layout stability marks success/end_flag without unstable_envs."""
    return {
        i
        for i in range(n)
        if i in env.unstable_envs
        or not env.success[i]
        or env.end_flag[i]
        or not env.scene_manager.layout_manager.layout_valid[i]
    }


class NativeLoop:
    def __init__(self, env, cfg):
        from XPolicyLab.utils.process_data import pack_robot_state, unpack_robot_state

        self.env, self.cfg = env, cfg
        self.pack, self.unpack = pack_robot_state, unpack_robot_state
        self.pools = layout_pools(cfg["layout_root"], cfg["task"])
        self.n = 0
        self.mode = None
        if "train_reset_camera_stride" in cfg or "eval_reset_camera_stride" in cfg:
            from camera_warmup import setup_scene
            native_setup = env.setup_scene

            def prepare_scene():
                stride = cfg.get(f"{self.mode}_reset_camera_stride", 5)
                if stride == 5:
                    return native_setup()
                print(f"[dojo-grpo] {self.mode} reset camera stride={stride}", flush=True)
                return setup_scene(env, stride)

            env.setup_scene = prepare_scene
        self.last_obs = None
        self.output = Path(cfg["output"])
        self.output.mkdir(parents=True, exist_ok=True)
        # The accepted lean collection already disables streaming this way.
        env._stream_vision = lambda *args, **kwargs: None
        env.save_video = lambda *args, **kwargs: None
        self.totals = {
            "reset_seconds": 0.0,
            "action_seconds": 0.0,
            "observation_seconds": 0.0,
        }
        self.trial_profile = {}
        from render_profile import instrument
        instrument(self)
        self.invalid_layouts = {
            mode: set(cfg.get("invalid_layouts", {}).get(mode, []))
            for mode in self.pools
        }
        self.study_stage = json.loads((self.output.parent/"active-renderer.json").read_text()).get("stage","reference")
        previous = self.output / "invalid-resets.jsonl"
        if previous.is_file():
            for row in map(json.loads, previous.read_text().splitlines()):
                if row.get("study_stage") != self.study_stage:
                    continue
                if row["mode"] == "train" and cfg.get("use_native_layout_check", cfg["task"] == "pour_liquid_into_cup"):
                    continue
                self.invalid_layouts[row["mode"]].update(row["invalid_layouts"])

    def progress(self, phase, **extra):
        save(
            self.output / "progress.json",
            dict(
                time=time.time(),
                phase=phase,
                counts=self.env.take_action_cnt,
                **self.totals,
                **extra,
            ),
        )

    def observations(self):
        t = time.monotonic()
        rows = self.env.get_obs_batch(env_idx_list=list(range(self.n)), last_frame=True)
        result = {
            "main_images": np.stack(
                [
                    image_hwc(x, ["cam_high", "cam_head", "head_camera", "top_camera"])
                    for x in rows
                ]
            ),
            "wrist_images": np.stack(
                [
                    np.stack(
                        [
                            image_hwc(
                                x,
                                [
                                    "cam_left_wrist",
                                    "left_camera",
                                    "left_wrist",
                                    "wrist_left",
                                ],
                            ),
                            image_hwc(
                                x,
                                [
                                    "cam_right_wrist",
                                    "right_camera",
                                    "right_wrist",
                                    "wrist_right",
                                ],
                            ),
                        ]
                    )
                    for x in rows
                ]
            ),
            "states": np.stack(
                [
                    self.pack(
                        x, "joint", self.env.robot_action_dim_info, source_type="obs"
                    )
                    for x in rows
                ]
            ).astype(np.float32),
            "task_descriptions": [x["instruction"] for x in rows],
            "extra_view_images": None,
        }
        self.totals["observation_seconds"] += time.monotonic() - t
        return result

    def reset(self, request):
        requested_ids = list(request["layout_ids"])
        ids = list(requested_ids)
        self.n = len(ids)
        self.mode = request["mode"]
        group = int(request["group_size"])
        assert self.n <= self.env.num_envs
        assert all(len(set(ids[i : i + group])) == 1 for i in range(0, self.n, group))
        pool = self.pools[self.mode]
        native_layout_check = self.cfg.get("use_native_layout_check", self.cfg["task"] == "pour_liquid_into_cup")
        native_train = native_layout_check and self.mode == "train"
        invalid = self.invalid_layouts[self.mode]
        spare_order = None
        if native_train:
            invalid = set()
            log = self.output / "invalid-resets.jsonl"
            if log.is_file():
                for line in log.read_text().splitlines():
                    row = json.loads(line)
                    if row.get("request_id") == request["request_id"]:
                        invalid.update(row["invalid_layouts"])
            rng = np.random.default_rng([int(self.cfg["gpu"]), *requested_ids])
            spare_order = rng.permutation(len(pool)).tolist()
        ids, replacements = replace_invalid_layouts(
            ids,
            invalid,
            len(pool),
            group,
            int(self.cfg["gpu"]) % 2, order=spare_order,
        )
        # Exact accepted SeedManager mechanism; native layout loading is unchanged.
        self.env.seed_manager.seed_info = {i: dict(row) for i, row in enumerate(pool)}
        self.env.seed_manager.seed_list = list(range(len(pool)))
        self.env.seed_manager.st_idx = 0
        self.env.seed_manager.ed_idx = len(pool)
        self.env.seed_manager.idx = 0
        self.env.seed_manager._current_batch_seeds = None
        self.train_renderer = json.loads((self.output.parent/"active-renderer.json").read_text())["training"]
        if self.train_renderer not in ("native","chunk"):
            raise ValueError("Unknown train renderer")
        with (self.output/"requested-layouts.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(time=time.time(),mode=self.mode,requested=requested_ids,renderer=self.train_renderer if self.mode=="train" else self.cfg.get("eval_renderer", "native")))+"\n")
        self.progress("reset_started", mode=self.mode, layout_ids=ids)
        start = time.monotonic()
        from initial_state import audit_objects
        from utils.cluttered_generator import UnStableError

        max_attempts = int(self.cfg.get("max_reset_attempts", 3))
        for attempt in range(max_attempts):
            attempt_started = time.monotonic()
            try:
                self.env.reset(ids)
            except UnStableError:
                if not invalid_reset_slots(self.env, self.n):
                    raise
            bad = invalid_reset_slots(self.env, self.n)
            object_audit = None
            if not bad and not native_layout_check:
                object_audit = audit_objects(
                    self.env, self.n, group, raise_on_mismatch=False,
                    rotation_limit_deg=2.0,
                )
                bad.update(object_audit["bad_slots"])
            with (self.output / "timing.jsonl").open("a") as stream:
                stream.write(json.dumps({"event": "reset_attempt", "time": time.time(), "mode": self.mode, "seconds": time.monotonic()-attempt_started, "invalid_slots": len(bad)}) + "\n")
            if not bad:
                break
            failed = {ids[i] for i in bad}
            invalid.update(failed)
            with (self.output / "invalid-resets.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "mode": self.mode,
                            "study_stage": self.study_stage,
                            "attempt": attempt,
                            "layout_ids": ids,
                            "bad_slots": sorted(bad),
                            "request_id": request.get("request_id"),
                            "invalid_layouts": sorted(failed),
                            "object_audit": object_audit,
                        }
                    )
                    + "\n"
                )
            if attempt == max_attempts - 1:
                raise UnStableError(
                    f"{max_attempts} invalid reset waves; return to fallback"
                )
            ids, changes = replace_invalid_layouts(
                ids,
                invalid,
                len(pool),
                group,
                int(self.cfg["gpu"]) % 2, order=spare_order,
            )
            replacements.extend(changes)
        self.totals["reset_seconds"] += time.monotonic() - start
        # EvalEnv.run_eval registers these AFTER reset, which clears all checks.
        # We replace its policy loop only; the native success rule stays intact.
        self.env.run_reward()
        if hasattr(self.env, "get_score"):
            self.env.get_score()
        manager = self.env.reward_manager
        registered = [
            len(manager.check_list[i])
            + len(manager.final_check_list[i])
            + len(manager.trigger_check_list[i])
            for i in range(self.n)
        ]
        if not all(registered):
            raise RuntimeError("Native task has no registered success conditions")
        self.bottles = None
        if self.cfg.get("training_reward") in ("bottle_quarters", "bottle_official", "bottle_stages"):
            if self.cfg["task"] != "put_bottles_into_dustbin" or any(
                len(manager.score_list[i]) != 4 for i in range(self.n)
            ):
                raise ValueError("Bottle rewards require four registered native stages")
            self.bottles = BottleProgress(self.n)
        self.last_obs = self.observations()
        self.wave_layouts = [pool[i]["source_layout_id"] for i in ids]
        self.wave_recorded = False
        self.trial_profile.clear()
        if self.cfg.get("bottle_geometry"):
            from bottle_geometry import configure
            configure(self)
        if self.cfg.get("profile_physics_parts"):
            from render_profile import instrument_physics_parts
            instrument_physics_parts(self)
        prompts = self.last_obs["task_descriptions"]
        if any(len(set(prompts[j:j+group])) != 1 for j in range(0, self.n, group)):
            raise RuntimeError("Instructions differ within a GRPO layout group")
        states = self.last_obs["states"].reshape(-1, group, 14)
        gap = float(np.abs(states - states[:, :1]).max())
        audit = {
            "mode": self.mode,
            "layout_ids": ids,
            "group_size": group,
            "requested_layout_ids": requested_ids,
            "physical_reset_replacements": replacements,
            "registered_success_conditions": registered,
            "group_state_max_abs": gap,
            "layouts": [pool[i]["digest"] for i in ids],
        }
        audit["objects"] = object_audit
        if not native_layout_check and gap > 0.01:
            raise RuntimeError(f"Group initial robot state mismatch: {gap}")
        save(self.output / "reset-audit.json", audit)
        probe = self.output / "initial-observation.npz"
        if not probe.exists():
            np.savez(probe, **{k: v for k, v in self.last_obs.items() if v is not None})
        self.progress("reset_complete", audit=audit)
        return {"obs": self.last_obs, "audit": audit}

    def step(self, request):
        assert request["mode"] == self.mode, "Mode must be selected by a full reset"
        actions = np.asarray(request["actions"], dtype=np.float32)
        assert (
            actions.ndim == 3 and actions.shape[0] == self.n and actions.shape[2] == 14
        )
        if not np.isfinite(actions).all():
            raise ValueError("Nonfinite physical actions")
        horizon = actions.shape[1]
        capture_every_action = bool(
            request.get(
                "capture_every_action", self.cfg.get("capture_every_action", True)
            )
        )
        if self.mode == "train":
            skip = self.train_renderer == "chunk"
        else:
            skip = self.cfg.get("eval_renderer", "native") == "chunk"
        step_start = time.monotonic()
        before = np.asarray(self.env.end_flag[: self.n], dtype=bool).copy()
        dones = np.zeros((self.n, horizon), bool)
        success = np.zeros_like(dones)
        if self.bottles is not None:
            increments = np.zeros(dones.shape, dtype=np.float32)
        for t in range(horizon):
            active = [i for i in range(self.n) if not self.env.end_flag[i]]
            if active:
                controls = [
                    self.unpack(
                        actions[i, t],
                        "joint",
                        self.env.robot_action_dim_info,
                        source_type="obs",
                    )
                    for i in active
                ]
                start = time.monotonic()
                self.env.take_action_batch(controls, env_idx_list=active)
                if any(i < self.n for i in self.env.unstable_envs):
                    raise RuntimeError(
                        "Physics-invalid rollout: do not score it as policy failure"
                    )
                self.totals["action_seconds"] += time.monotonic() - start
                # Keep native renderer history and failure checks at every action.
                # Only omit CPU readback/deepcopy of images the policy never uses.
                if capture_every_action:
                    self.last_obs = self.observations()
                elif t < horizon - 1:
                    start = time.monotonic()
                    if self.env.physx_monitor_enabled:
                        self.env._check_physx_broken_envs()
                        self.env._check_endpose_finite(list(range(self.n)))
                    if not skip:
                        self.env.obs_manager.render_for_capture()
                    self.totals["observation_seconds"] += time.monotonic() - start
            dones[:, t] = self.env.end_flag[: self.n]
            success[:, t] = np.asarray(self.env.success[: self.n]) & dones[:, t]
            if self.bottles is not None:
                active_before_action = ~(before if t == 0 else dones[:, t - 1])
                increments[:, t] = self.bottles.advance(
                    self.env.reward_manager.score_completed_count[: self.n],
                    success[:, t], active_before_action, self.env.take_action_cnt[: self.n],
                    stage_credit=self.mode == "train" and self.cfg.get("training_reward") == "bottle_stages",
                )
        if not capture_every_action:
            self.last_obs = self.observations()
        rewards, terms, truncs = terminal_arrays(before, dones, success)
        if self.bottles is not None:
            if self.mode == "train" and self.cfg.get("training_reward") == "bottle_official":
                # Successful lanes already received 1 at their first terminal action.
                failed = np.flatnonzero(~before & truncs[:, -1])
                if failed.size:
                    points = self.env.reward_manager.get_score(self.env.success)
                    final_action = np.argmax(dones[failed], axis=1)
                    rewards[failed, final_action] = np.asarray(points, dtype=np.float32)[failed] / 100
            elif self.mode == "train":
                rewards = increments
            self.bottles.episode_return += rewards.sum(axis=1)
        if dones[:, -1].all() and not self.wave_recorded:
            record = {"time": time.time(), "mode": self.mode, "rows": [
                {"layout": int(self.wave_layouts[i]), "success": bool(success[i, -1]),
                 "actions": int(self.env.take_action_cnt[i])} for i in range(self.n)]}
            if self.bottles is not None:
                for i, row in enumerate(record["rows"]):
                    row.update(self.bottles.episode(i))
            with (self.output / "completed-waves.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            geometry = {}
            if self.cfg.get("bottle_geometry"):
                from bottle_geometry import finish_wave
                finish_wave(self)
                geometry["bottle_geometry"] = self.geometry_receipt.copy()
            with (self.output / "timing.jsonl").open("a") as stream:
                stream.write(json.dumps({"event":"wave_complete", "time":time.time(), "mode":self.mode, "timed_operations":dict(self.trial_profile), **geometry, **self.totals})+"\n")
            self.wave_recorded = True
        self.progress("chunk_complete", successes=int(success[:, -1].sum()))
        return {
            "obs": self.last_obs,
            "rewards": rewards,
            "terminations": terms,
            "truncations": truncs,
            "success": success[:, -1],
            "counts": self.env.take_action_cnt[: self.n],
            "trial_seconds": time.monotonic()-step_start,
            "trial_profile": dict(self.trial_profile),
        }

    def serve(self):
        recycle = False
        socket = Path(self.cfg["socket"])
        socket.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        key = Path(self.cfg["authkey"]).read_bytes()
        with Listener(str(socket), family="AF_UNIX", authkey=key) as listener:
            os.chmod(socket, 0o600)
            self.progress("ready", pools={k: len(v) for k, v in self.pools.items()})
            while True:
                with listener.accept() as connection:
                    op = None
                    try:
                        request = connection.recv()
                        op = request["op"]
                        if op == "describe":
                            value = {
                                "pools": {k: len(v) for k, v in self.pools.items()},
                                "num_envs": self.env.num_envs,
                            }
                        elif op == "reset":
                            fresh = self.cfg.get("fresh_process_per_wave")
                            shard_first_wave = self.cfg.get(request["mode"] + "_sim_processes", 1) > 1
                            if fresh and (self.mode is not None or shard_first_wave):
                                from native_shards import remember_mode
                                remember_mode(self.cfg, request["mode"])
                                connection.send({"ok": False, "restart_native": True})
                                recycle = True
                                break
                            value = self.reset(request)
                        elif op == "step":
                            value = self.step(request)
                        elif op == "set_capture_mode":
                            self.cfg["capture_every_action"] = bool(
                                request["capture_every_action"]
                            )
                            value = {
                                "capture_every_action": self.cfg["capture_every_action"]
                            }
                        elif op == "close":
                            connection.send({"ok": True, "value": None})
                            break
                        else:
                            raise ValueError(f"Unknown op {op}")
                        connection.send({"ok": True, "value": value})
                    except Exception as exception:
                        error = traceback.format_exc()
                        print(error, flush=True)
                        if (
                            op == "reset"
                            and self.cfg.get("fresh_process_per_wave")
                            and type(exception).__name__ == "UnStableError"
                        ):
                            connection.send({"ok": False, "restart_native": True})
                            recycle = True
                            break
                        connection.send({"ok": False, "error": error})
        socket.unlink(missing_ok=True)
        return recycle


def main():
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    cfg = json.loads(Path(os.environ["DOJO_GRPO_NATIVE_CONFIG"]).read_text())
    from native_shards import launch_if_requested
    launch_if_requested(cfg, Path(__file__).resolve())
    from dojo_reset_pair import maybe_run, run_in_shadow
    try:
        maybe_run(cfg, Path(__file__).resolve())
    except Exception:
        traceback.print_exc()
    root = Path(cfg["repo"])
    sys.path[:0] = [str(root), str(root / "XPolicyLab")]
    # Native main performs AppLauncher before simulator imports, GPU binding,
    # zero-delay rendering, config processing and PhysX monitoring unchanged.
    import src.eval_client.eval_env as environment
    import src.eval_client.main as native

    class NoPolicyClient:
        def __init__(self, **kwargs):
            pass

        def call(self, **kwargs):
            return None

        def close(self):
            pass

    environment.WsModelClient = NoPolicyClient
    factory = native.create_eval_env

    def serve(config, app, **kwargs):
        print("[dojo-grpo] constructing native environments", flush=True)
        if cfg.get("need_planner") is False:
            from omegaconf import OmegaConf
            for robot in config.robot.robots:
                OmegaConf.update(robot, "need_planner", False, force_add=True)
        env = factory(config, app, **kwargs)
        if cfg.get("need_planner") is False:
            print(f"[dojo-grpo] joint policy, active cuRobo planners={len(env.robot_manager.planner)}", flush=True)
        try:
            loop = NativeLoop(env, cfg)
            if os.environ.get("DOJO_RESET_PAIR_CHILD"):
                run_in_shadow(loop, os.environ["DOJO_RESET_PAIR_CHILD"])
            elif loop.serve():
                # Match upstream shell-level recovery: exit the native process
                # instead of retaining corrupted physics/renderer state.
                sys.stdout.flush()
                os._exit(75)
        finally:
            env.close()
            app.close()
        raise SystemExit(0)

    native.create_eval_env = serve
    native.MAX_INPROC_RESTARTS = 0
    native.main()


if __name__ == "__main__":
    main()
