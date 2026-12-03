# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Add explicit per-step capture to the accepted old RoboTwin native loop."""

import argparse
from pathlib import Path


def replace_once(text, old, new):
    assert text.count(old) == 1, f"native-loop anchor changed: {old!r}"
    return text.replace(old, new, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()
    path = args.repo / "robots/robotwin/rlinf_env.py"
    text = path.read_text(encoding="utf-8")
    if "RPENT_RECOVERY_RECORD_DIR" not in text:
        text = replace_once(text, "        frames: list[np.ndarray] = []\n", '''        frames: list[np.ndarray] = []
        from os import environ

        capture_dir = environ.get("RPENT_RECOVERY_RECORD_DIR")
        stage_feedback = environ.get("RPENT_VISUAL_STAGE_TOOLS") == "1"
        if capture_dir:
            import json
            from pathlib import Path
            from robots.robotwin.recovery_capture import capture_before, record_step

            if action_type != "qpos":
                raise ValueError("recovery capture requires native QPOS14 actions")
            labels = json.loads((Path(capture_dir) / "phase.json").read_text())
''')
        text = replace_once(text, '                sub_env.task.take_action(action, action_type=action_type)\n', '''                if capture_dir:
                    before_sample = capture_before(
                        self, sub_env, _camera_meta(self._get_camera(sub_env, "head"))
                    )
                sub_env.task.take_action(action, action_type=action_type)
''')
        text = replace_once(text, '                per_step.append({"episode_status": step_status})\n', '''                step_info = {"episode_status": step_status}
                if capture_dir or stage_feedback:
                    step_state = self._robot_state(sub_env)
                    step_info["qpos_target14"] = step_state["qpos_target14"].copy()
                    if capture_dir:
                        record_step(
                            capture_dir, labels, before, before_sample,
                            action, step_state, step_status,
                        )
                per_step.append(step_info)
''')
        path.write_text(text, encoding="utf-8")
    (args.repo / "robots/robotwin/recovery_capture.py").write_bytes(
        Path(__file__).with_name("recovery_capture.py").read_bytes()
    )


if __name__ == "__main__":
    main()
