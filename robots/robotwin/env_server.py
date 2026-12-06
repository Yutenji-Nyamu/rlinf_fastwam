# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RPC server owning one RLinf RoboTwin environment."""

from __future__ import annotations

import argparse
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

# Support direct execution from an RPent checkout before package imports.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rpent.robots.components.env_facade_base import BaseEnvFacade
from rpent.utils.logging import get_logger
from rpent.utils.serialization import to_numpy_tree

logger = get_logger("robotwin_env_server")


@lru_cache(maxsize=None)
def _evaluation_language(task_config: str, task_name: str, seed: int) -> str | None:
    """Return the published language for an exact standard evaluation episode."""
    table_path = Path(__file__).resolve().parent / "eval" / f"{task_config}.json"
    if not table_path.is_file():
        return None
    table = json.loads(table_path.read_text())
    matches = [
        entry["task_language"]
        for entry in table.get("tasks", {}).get(task_name, [])
        if int(entry["seed"]) == int(seed)
    ]
    if len(matches) > 1:
        raise RuntimeError(
            f"duplicate RoboTwin language entries for {task_name} seed {seed}"
        )
    if not matches:
        return None
    language = matches[0]
    if not isinstance(language, str) or not language.strip():
        raise RuntimeError(
            f"invalid RoboTwin language entry for {task_name} seed {seed}"
        )
    return language.strip()


def _teardown_env(env: Any) -> None:
    """Release an environment across RLinf teardown API versions."""
    offload = getattr(env, "offload", None)
    if callable(offload):
        offload(clear_cache=True)
        return

    close = getattr(env, "close", None)
    if callable(close):
        close(clear_cache=True)
        return

    raise RuntimeError(
        f"{type(env).__name__} provides neither callable offload() nor close() "
        "for teardown"
    )


from omegaconf import OmegaConf  # noqa: E402
from robotwin.assets import validate_root  # noqa: E402
from robotwin.config import load_task_config  # noqa: E402

from robots.robotwin.reward_compat import install_native_reward_compat  # noqa: E402
from robots.robotwin.rlinf_env import RoboTwinAgentEnv  # noqa: E402
from robots.robotwin.robot_spec import RoboTwinActionType  # noqa: E402


class RoboTwinEnvFacade(BaseEnvFacade):
    """Expose common and typed RoboTwin environment RPC contracts."""

    def __init__(self, env: Any, *, metadata: dict[str, Any]):
        self._env = env
        self._metadata = dict(metadata)
        super().__init__()

    def _strip_single_env_value(self, value: Any, name: str) -> Any:
        """Remove one leading single-environment batch dimension."""
        if value is None:
            return None
        if hasattr(value, "shape"):
            shape = tuple(value.shape)
            if not shape or shape[0] != 1:
                raise RuntimeError(
                    f"{name} must have leading env dimension 1, got {shape}"
                )
            return value[0]
        if isinstance(value, list):
            if len(value) != 1:
                raise RuntimeError(
                    f"{name} must contain one environment, got {len(value)}"
                )
            return value[0]
        raise RuntimeError(f"{name} is missing a single-environment batch dimension")

    def _strip_single_env_observation(self, observation: Any) -> dict[str, Any]:
        if not isinstance(observation, dict):
            raise TypeError(
                f"RoboTwin observation must be a mapping, got {observation!r}"
            )
        return {
            key: self._strip_single_env_value(value, f"observation.{key}")
            for key, value in observation.items()
        }

    def _strip_single_signal(self, value: Any, name: str) -> Any:
        if (
            hasattr(value, "detach")
            and hasattr(value, "cpu")
            and hasattr(value, "numpy")
        ):
            value = value.detach().cpu().numpy()
        array = np.asarray(value).reshape(-1)
        if array.size != 1:
            raise RuntimeError(
                f"{name} must contain one environment, got {array.shape}"
            )
        return array[0].item()

    def _register_rpc(self) -> None:
        super()._register_rpc()
        self._rpc["env.plan_arm_path"] = self.plan_arm_path
        if os.environ.get("RPENT_TEACHER_DIAGNOSTICS") == "1":
            self._rpc["recovery.expert_scene"] = self.expert_scene
            self._rpc["recovery.expert_stage"] = self.expert_stage
            self._rpc["recovery.constrained_path"] = self.expert_constrained_path
            self._rpc["recovery.finger_contacts"] = self.expert_finger_contacts
            self._rpc["recovery.held_placement"] = self.official_held_placement
        if os.environ.get("RPENT_TEACHER_DIAGNOSTICS") == "1" and self._metadata.get("task_name") in ("stamp_seal", "handover_block", "hanging_mug"):
            self._rpc["recovery.goal_outcome"] = self.recovery_goal_outcome
            if self._metadata["task_name"] == "hanging_mug":
                self._rpc["recovery.mug_hang_poses"] = self.mug_hang_poses

    def expert_scene(self):
        from robots.robotwin.expert_stages import native_scene
        env=self._env._sub_env(0)
        with env.lock:return native_scene(env.task)

    def expert_stage(self,arm,action,**kwargs):
        from robots.robotwin.expert_stages import native_stage
        env=self._env._sub_env(0)
        with env.lock:return native_stage(env.task,arm,action,**kwargs)

    def expert_finger_contacts(self,actor,arm):
        from robots.robotwin.expert_stages import native_finger_contacts
        env=self._env._sub_env(0)
        with env.lock:return native_finger_contacts(env.task,actor,arm)

    def official_held_placement(self):
        from robots.robotwin.expert_stages import official_held_placement
        env=self._env._sub_env(0)
        with env.lock:return official_held_placement(env.task,self._metadata['task_name'])

    def expert_constrained_path(self,arm,pose,constraint):
        if arm not in ('left','right'):raise ValueError('Expected left or right arm')
        env=self._env._sub_env(0)
        with env.lock:
            planned=getattr(env.task.robot,f'{arm}_plan_path')(pose,constraint_pose=constraint)
            steps=planned.get('position') if planned.get('status')=='Success' else None
            return dict(status=planned.get('status','Unknown'),positions=np.asarray(steps).tolist() if steps is not None else [])

    def mug_hang_poses(self) -> dict[str, list]:
        """Compute the official expert's EEF waypoints for a mug held in the right hand."""
        sub_env = self._env._sub_env(0)
        with sub_env.lock:
            task = sub_env.task
            if not task.plan_success:
                raise RuntimeError("RoboTwin placement geometry is unavailable after planning failure")
            options = dict(arm_tag="right", target_pose=task.rack.get_functional_point(0),
                           functional_point_id=0, constrain="align", pre_dis_axis="fp")
            return {key: np.asarray(task.get_place_pose(task.mug, pre_dis=dist, **options)).tolist()
                    for key, dist in (("approach", 0.05), ("seat", -0.05))}

    def recovery_goal_outcome(self) -> dict[str, Any]:
        """Explain the evaluator's placement and release conditions after a repair."""
        sub_env = self._env._sub_env(0)
        with sub_env.lock:
            task = sub_env.task
            if self._metadata["task_name"] == "hanging_mug":
                handle = np.asarray(task.mug.get_functional_point(0))[:3]
                tip = np.asarray(task.rack.get_functional_point(0))[:3]
                middle = (np.asarray(task.rack.get_pose().p) + tip) / 2
                return {
                    "target_minus_handle_xy_mm": (1000 * (middle[:2] - handle[:2])).tolist(),
                    "mug_center_xyz_mm": (1000 * np.asarray(task.mug.get_pose().p)).tolist(),
                    "handle_height_mm": float(1000 * handle[2]),
                    "xy_tolerance_mm_each": 20, "minimum_height_mm": 860,
                    "right_gripper_open": bool(task.is_right_gripper_open()),
                }
            if self._metadata["task_name"] == "handover_block":
                box = task.box.get_functional_point(0, "pose").p
                pad = task.target_box.get_functional_point(1, "pose").p
                return {
                    "target_minus_block_xyz_mm": (1000 * (np.asarray(pad) - np.asarray(box))).tolist(),
                    "xyz_tolerance_mm": [30, 30, 10],
                    "right_gripper_open": bool(task.is_right_gripper_open()),
                }
            delta = np.asarray(task.target.get_pose().p)[:2] - np.asarray(task.seal.get_pose().p)[:2]
            return {
                "target_minus_seal_xy_mm": (1000 * delta).tolist(),
                "xy_tolerance_mm_each": 10,
                "left_gripper_open": bool(task.robot.is_left_gripper_open()),
                "right_gripper_open": bool(task.robot.is_right_gripper_open()),
            }

    def get_action_spec(self) -> dict[str, Any]:
        """Delegate the native action layouts to the active runtime."""
        return self._env.get_action_spec()

    def get_env_meta(self) -> dict[str, Any]:
        """Return immutable identity for endpoint compatibility checks."""
        return dict(self._metadata)

    def close(self):
        _teardown_env(self._env)

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        seed = int(self._metadata["seed"])
        observation, info = self._env.reset(env_idx=[0], env_seeds=[seed])
        episode_status = info["episode_status"]
        if episode_status["actual_seed"] != seed:
            raise RuntimeError(
                "RoboTwin exact seed mismatch: "
                f"requested {seed}, initialized {episode_status['actual_seed']}"
            )
        instruction_source = "native"
        task_name = self._metadata.get("task_name")
        task_config = self._metadata.get("task_config")
        if isinstance(task_name, str) and isinstance(task_config, str):
            published = _evaluation_language(task_config, task_name, seed)
            if published is not None:
                self._env.set_task_language(published, env_id=0)
                instruction_source = "evaluation_seed_table"
        instruction = self._env.get_task_language(0)
        info["requested_seed"] = seed
        info["instruction"] = instruction
        info["instruction_source"] = instruction_source
        return self._strip_single_env_observation(observation), info

    def step(
        self, action, *, action_type: RoboTwinActionType = "qpos"
    ) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        expected_dim = 14 if action_type == "qpos" else 16
        array = np.asarray(action, dtype=np.float64)
        if array.shape != (expected_dim,):
            raise ValueError(
                f"RoboTwin common action must have shape ({expected_dim},)"
            )
        if not np.isfinite(array).all():
            raise ValueError("RoboTwin common action must contain only finite values")
        observation, reward, terminated, truncated, info = self._env.step(
            array, action_type=action_type
        )
        return (
            self._strip_single_env_observation(observation),
            self._strip_single_signal(reward, "reward"),
            bool(self._strip_single_signal(terminated, "terminated")),
            bool(self._strip_single_signal(truncated, "truncated")),
            info,
        )

    def chunk_step(
        self,
        actions,
        *,
        action_type: RoboTwinActionType = "qpos",
        return_all_frames: bool = False,
    ) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        expected_dim = 14 if action_type == "qpos" else 16
        array = np.asarray(actions, dtype=np.float64)
        if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] != expected_dim:
            raise ValueError(
                f"RoboTwin common actions must have shape [N,{expected_dim}], N >= 1"
            )
        if not np.isfinite(array).all():
            raise ValueError("RoboTwin common actions must contain only finite values")
        observation_list, rewards, terminated, truncated, info_list = (
            self._env.chunk_step(
                array, action_type=action_type, return_all_frames=return_all_frames
            )
        )
        if len(observation_list) != 1 or len(info_list) != 1:
            raise RuntimeError(
                "RoboTwin chunk_step must return one environment, got "
                f"{len(observation_list)} obs / {len(info_list)} info"
            )
        observation = observation_list[0]
        if return_all_frames:
            observation = {
                "frames": observation["frames"],
                "final": self._strip_single_env_observation(observation["final"]),
            }
        else:
            observation = self._strip_single_env_observation(observation)
        return (
            observation,
            np.asarray(rewards)[0],
            np.asarray(terminated, dtype=bool)[0],
            np.asarray(truncated, dtype=bool)[0],
            info_list[0],
        )

    def render_camera(self, camera_name: str, depth: bool = False) -> Any:
        return self._env.render_camera(camera_name, depth=depth, env_id=0)

    def get_camera_meta(self, camera_name: str) -> dict[str, Any]:
        return self._env.get_camera_meta(camera_name, env_id=0)

    def get_task_language(self) -> str:
        return self._env.get_task_language(env_id=0)

    def plan_arm_path(self, arm: str, target_pose) -> dict[str, Any]:
        return self._env.plan_arm_path(0, arm, target_pose)

    def _dispatch(self, method: str, args: tuple, kwargs: dict) -> Any:
        return to_numpy_tree(super()._dispatch(method, args, kwargs))


def build_env_cfg(
    *,
    task_name: str,
    task_config: str,
    seed: int,
    assets_path: str,
    max_episode_steps: int = 10000,
) -> Any:
    """Build a single-env RLinf config from packaged RoboTwin resources."""
    native_task_config = OmegaConf.create(load_task_config(task_config))
    step_limit = int(max_episode_steps)
    native_task_config.task_name = task_name
    native_task_config.task_config = task_config
    native_task_config.step_lim = step_limit
    native_task_config.ckpt_setting = "hybrid_lingbot"
    native_task_config.policy_name = "hybrid_lingbot"
    native_task_config.planner_backend = "curobo"
    native_task_config.eval_video_log = False
    native_task_config.render_freq = 0

    return OmegaConf.create(
        {
            "env_type": "robotwin",
            "initial_env_seeds": [int(seed)],
            "auto_reset": False,
            "ignore_terminations": False,
            "reward_coef": 1.0,
            "use_custom_reward": True,
            "use_rel_reward": True,
            "center_crop": False,
            "seed": seed,
            "group_size": 1,
            "use_fixed_reset_state_ids": True,
            "max_steps_per_rollout_epoch": step_limit,
            "max_episode_steps": step_limit,
            "is_eval": True,
            "assets_path": assets_path,
            "seeds_path": None,
            "video_cfg": {
                "save_video": False,
                "info_on_video": False,
                "video_base_dir": None,
            },
            "enable_offload": False,
            "task_config": native_task_config,
        }
    )


def make_env(
    task_name: str,
    task_config: str,
    seed: int,
    assets_path: str,
    max_episode_steps: int = 10000,
) -> RoboTwinAgentEnv:
    """Construct the only simulator owner used by an RPent run."""
    from robots.robotwin.lazy_curobo import install_lazy_curobo
    install_lazy_curobo()
    # Temporary workaround for the pinned RoboTwin place_fan reward-construction
    # bug. Remove after the RoboTwin dependency includes the upstream fix.
    install_native_reward_compat(task_name)
    assets_identity = validate_root(assets_path)
    resolved_assets_path = Path(assets_identity["root"])
    os.environ["ROBOTWIN_ASSETS_PATH"] = str(resolved_assets_path)
    os.environ["ROBOTWIN_ASSETS_ROOT"] = str(resolved_assets_path)
    logger.info("RoboTwin assets: %s", assets_identity)
    print(
        f"robotwin_assets {json.dumps(assets_identity, sort_keys=True)}",
        flush=True,
    )
    cfg = build_env_cfg(
        task_name=task_name,
        task_config=task_config,
        seed=seed,
        assets_path=str(resolved_assets_path),
        max_episode_steps=max_episode_steps,
    )
    return RoboTwinAgentEnv(
        cfg=cfg,
        num_envs=1,
        seed_offset=0,
        total_num_processes=1,
        worker_info=None,
        record_metrics=False,
    )


def main() -> None:
    from robots.robotwin.robot_spec import ROBOTWIN_TASK_CONFIGS

    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=["socket", "http"], default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--task-name", required=True)
    parser.add_argument(
        "--task-config",
        choices=ROBOTWIN_TASK_CONFIGS,
        required=True,
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=10000,
        help="Episode action budget for the RPent RoboTwin agent runtime.",
    )
    parser.add_argument("--assets-path", required=True)
    parser.add_argument("--parent-watch", action="store_true")
    args = parser.parse_args()

    env = make_env(
        args.task_name,
        args.task_config,
        args.seed,
        args.assets_path,
        args.max_episode_steps,
    )
    from robots.robotwin.robot_spec import env_runtime_contract

    facade = RoboTwinEnvFacade(
        env,
        metadata=env_runtime_contract(
            task_name=args.task_name,
            task_config=args.task_config,
            seed=args.seed,
            max_episode_steps=args.max_episode_steps,
        ),
    )
    facade.serve(
        transport=args.transport,
        host=args.host,
        port=args.port,
        parent_watch=args.parent_watch,
    )


if __name__ == "__main__":
    main()
