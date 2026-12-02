"""Port the accepted Sidney guidance adapter to RPent d712902's AM interface."""

from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path

from apply_inference_patch import replace_once


HERE = Path(__file__).resolve().parent


def build_changes(repo: Path) -> dict[str, tuple[str, str]]:
    changes = {}

    def read(name):
        return (repo / name).read_text(encoding="utf-8")

    def swap(text, before, after):
        return replace_once(text, before, after, name)

    name = "rpent/components/models/backends.py"
    old = text = read(name)
    text = swap(text, '"robotwin": ("lingbot",),', '"robotwin": ("lingbot", "pi05"),')
    changes[name] = (old, text)

    name = "robots/robotwin/primitives.py"
    old = text = read(name)
    text = swap(text, "from robots.robotwin.env_client import RoboTwinEnvClient\n", "from robots.robotwin.env_client import RoboTwinEnvClient\nfrom robots.robotwin.visual_guidance import attach_guidance\n")
    anchor = "    @tool\n    def wam_act("
    pi05_tool = '''    @tool
    def pi05_act(
        self,
        *,
        chunks: Annotated[int, Field(ge=1, json_schema_extra={"default": 4})] = 4,
        use_length: Annotated[int, Field(json_schema_extra={"default": 50, "const": 50})] = 50,
        prompt: str | None = None,
        instruction: str | None = None,
        guidance: dict[str, Any] | None = None,
    ) -> ToolResult:
        """Run Sidney QPOS14 H50/M10 with call-local instruction and head markers.

        guidance is {arm: left|right, grasp: [u,v]|null, release: [u,v]|null,
        frame_id: optional source-frame label}. Coordinates use the original
        head RGB. Grasp is a disc and release a plus; left is magenta and right
        cyan. Points remain fixed for this call. The legacy prompt is log-only.
        """
        if self.policy_backend != "pi05":
            raise ValueError("pi05_act requires the Sidney pi05 backend")
        if int(chunks) < 1 or int(use_length) != 50:
            raise ValueError("pi05 requires chunks >= 1 and use_length=50")
        return self._policy_act(
            chunks=int(chunks), use_length=50, prompt=prompt, action_type="qpos",
            override_prompt=False, instruction=instruction, guidance=guidance,
        )

'''
    text = swap(text, anchor, pi05_tool + anchor)
    text = swap(text, "        override_prompt: bool,\n", "        override_prompt: bool,\n        instruction: str | None = None,\n        guidance: dict[str, Any] | None = None,\n")
    text = swap(text, '            native_prompt = observation["task_language"]\n', '            observation = attach_guidance(\n                observation, instruction=instruction, guidance=guidance,\n            )\n            native_prompt = observation["task_language"]\n')
    changes[name] = (old, text)

    name = "robots/robotwin/toolkit.py"
    old = text = read(name)
    text = swap(text, '    "wam_act",\n', '    "wam_act",\n    "pi05_act",\n')
    anchor = '''            excluded = "lingbot_act" if self._policy_kind == "wam" else "wam_act"
            if definition.name == excluded:
'''
    replacement = '''            selected = (
                "wam_act" if self._policy_kind == "wam"
                else "pi05_act" if self._primitives.policy_backend == "pi05"
                else "lingbot_act"
            )
            if definition.name in {"lingbot_act", "pi05_act", "wam_act"} and definition.name != selected:
'''
    text = swap(text, anchor, replacement)
    changes[name] = (old, text)

    name = "robots/robotwin/robot_spec.py"
    old = text = read(name)
    text = swap(text, '            "wam_act" if kind == "wam" else "lingbot_act",', '            "wam_act" if kind == "wam" else "pi05_act" if getattr(args, "am_backend", None) == "pi05" else "lingbot_act",')
    text = swap(text, '    add_am_args(parser, platform="robotwin")\n', '    add_am_args(parser, platform="robotwin")\n    parser.add_argument("--pi05-rlinf-repo", help="Accepted Sidney RLinf source checkout")\n')
    text = swap(text, '            "policy_name": wam.backend if wam else MODEL_SPEC.policy_name,', '            "policy_name": wam.backend if wam else "pi05_sidney_robotwin" if am.backend == "pi05" else MODEL_SPEC.policy_name,')
    text = swap(text, '            "action_layout": "negotiated" if wam else MODEL_SPEC.action_layout,', '            "action_layout": "negotiated" if wam else "qpos14" if am.backend == "pi05" else MODEL_SPEC.action_layout,')
    anchor = '    owned_daemons: dict[str, ProcessDaemon] = {}\n'
    replacement = '''    # Preserve the accepted Sidney order: warm the policy before SAPIEN.
    if am.backend == "pi05" and selected == available:
        vla_daemons, vla_kwargs = _init_runtime(args, output_dir, dashboard_events, {"vla"})
        try:
            env_daemons, env_kwargs = _init_runtime(args, output_dir, dashboard_events, {"env"})
        except Exception:
            stop_owned_daemons({"vla": daemon for daemon in vla_daemons}, dashboard_events)
            raise
        return [*vla_daemons, *env_daemons], {**vla_kwargs, **env_kwargs}

    owned_daemons: dict[str, ProcessDaemon] = {}
'''
    text = swap(text, anchor, replacement)
    text = swap(text, '            vla_kwargs = _build_vla_runtime_kwargs(endpoint)\n', '''            if am.backend == "pi05":
                from robots.robotwin.pi05 import Pi05VLAClient
                from rpent.utils.rpc.http_rpc import HttpRpcClient

                model = Pi05VLAClient(HttpRpcClient(f"http://{host}:{port}"))
                model.validate_contract()
                vla_kwargs = {"model": model, "policy_kind": "vla", "policy_backend": "pi05"}
            else:
                vla_kwargs = _build_vla_runtime_kwargs(endpoint)
''')
    anchor = '    am = select_am(args, "robotwin")\n    if am.endpoint is not None:\n'
    text = swap(text, anchor, '''    am = select_am(args, "robotwin")
    if am.backend == "pi05":
        from robots.robotwin.pi05 import spawn_server

        return spawn_server(args, output_dir)
    if am.endpoint is not None:
''')
    changes[name] = (old, text)

    name = "robots/robotwin/prompt_bundle.py"
    old = text = read(name)
    text = swap(text, "from collections.abc import Mapping\n", "import os\nfrom collections.abc import Mapping\n")
    anchor = '    if variables.get("policy_backend") == "uniwam":\n'
    branch = '''    if variables.get("policy_backend") == "pi05":
        prompt = (
            explore_parts.system_prompt() if variables.get("mode") == "explore"
            else evaluate_parts.system_prompt(variables)
        )
        prompt = {
            key: value.replace("lingbot_act", "pi05_act").replace("LingBot-VLA", "Sidney pi0.5").replace("LingBot", "pi0.5")
            if isinstance(value, str) else value
            for key, value in prompt.items()
        }
        prompt["POLICY CONTRACT"] = "Use pi05_act: Sidney pi0.5, three RGB cameras, absolute QPOS14, H50/M10."
        mode = os.environ.get("RPENT_PI05_GUIDANCE_MODE", "legacy")
        if mode in ("language", "visual"):
            prompt["POLICY INSTRUCTION"] = (
                "Pass the complete current subtask using instruction=, preserving object identities "
                "and spatial relations. All robot motion must come from pi05_act. Observe after each call."
            )
        if mode == "visual":
            prompt["VISUAL GUIDANCE"] = (
                "Select the acting arm and grasp/release points in original head RGB pixels (u,v). "
                "Use pi05_act(instruction=..., guidance={arm: left|right, grasp: [u,v] or null, "
                "release: [u,v] or null, frame_id: source frame label}). The tool renders a grasp disc "
                "and release plus, magenta for left and cyan for right. Keep the full instruction. "
                "Reuse the original grasp and release coordinates in each H50 call for the same "
                "grasp-release substep, including the original grasp point after grasping. "
                "Select new points from the current observation only when starting or revising the substep. "
                "The legacy prompt= argument is log-only."
            )
        return prompt

'''
    text = swap(text, anchor, branch + anchor)
    text = swap(text, '        else "RLinf/LingBot-VLA-RoboTwin-EEF-ckpt1500"', '        else "Sidney pi0.5 RoboTwin" if variables.get("policy_backend") == "pi05"\n        else "RLinf/LingBot-VLA-RoboTwin-EEF-ckpt1500"')
    changes[name] = (old, text)

    changes["robots/robotwin/pi05.py"] = ("", (HERE / "pi05_latest.py").read_text(encoding="utf-8"))
    changes["robots/robotwin/visual_guidance.py"] = ("", (HERE / "visual_guidance.py").read_text(encoding="utf-8"))
    tests = (HERE / "test_rpent_guidance.py").read_text(encoding="utf-8").replace('vla_backend="pi05"', 'policy_backend="pi05"')
    changes["tests/unit_tests/robots/test_robotwin_guidance.py"] = ("", tests)
    changes["tests/unit_tests/robots/test_robotwin_guidance_registration.py"] = ("", (HERE / "test_latest_registration.py").read_text(encoding="utf-8"))
    name = "tests/unit_tests/robots/robotwin/test_robotwin_toolkit_contracts.py"
    old = text = read(name)
    text = swap(text, '        self.model = kwargs["model"]\n', '        self.model = kwargs["model"]\n        self.policy_backend = kwargs.get("policy_backend", "lingbot")\n')
    text = swap(text, '    def wam_act(self, **kwargs: Any) -> ToolResult:\n', '    def pi05_act(self, **kwargs: Any) -> ToolResult:\n        return self._operation("pi05_act", **kwargs)\n\n    def wam_act(self, **kwargs: Any) -> ToolResult:\n')
    text = swap(text, '    [("vla", "lingbot"), ("wam", "fast-wam"), ("wam", "uniwam")],', '    [("vla", "lingbot"), ("vla", "pi05"), ("wam", "fast-wam"), ("wam", "uniwam")],')
    text = swap(text, '        expected, common = EXPECTED_TOOLS, COMMON_TOOLS\n', '        expected, common = EXPECTED_TOOLS, COMMON_TOOLS\n        if policy_backend == "pi05":\n            expected = (EXPECTED_TOOLS - {"lingbot_act"}) | {"pi05_act"}\n')
    changes[name] = (old, text)
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--apply", action="store_true")
    target.add_argument("--output-tree", type=Path)
    parser.add_argument("--diff-file", type=Path)
    args = parser.parse_args()
    changes = build_changes(args.repo)
    patch = "".join(
        "".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True), fromfile=f"a/{name}", tofile=f"b/{name}"))
        for name, (before, after) in changes.items()
    )
    if args.diff_file:
        args.diff_file.parent.mkdir(parents=True, exist_ok=True)
        args.diff_file.write_text(patch, encoding="utf-8")
    elif not args.apply and not args.output_tree:
        print(patch, end="")
    destination = args.repo if args.apply else args.output_tree
    if destination is not None:
        for name, (_, content) in changes.items():
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    print(json.dumps({"files": list(changes), "written_to": str(destination) if destination else None}))


if __name__ == "__main__":
    main()
