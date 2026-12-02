"""Prepare/apply the focused visual-guidance patch to RPent 3d2d679.

No git, network, processes or GPU operations are performed. By default this
prints a diff; --output-tree writes a review copy, --apply updates the supplied
checkout. The source anchors deliberately target the accepted old adapter.
"""

from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def replace_once(text: str, before: str, after: str, label: str) -> str:
    count = text.count(before)
    if count != 1:
        raise ValueError(f"{label}: expected one source anchor, got {count}")
    return text.replace(before, after, 1)


def build_changes(repo: Path) -> dict[str, tuple[str, str]]:
    changes = {}
    name = "robots/robotwin/pi05.py"
    old = text = (repo / name).read_text(encoding="utf-8")
    text = replace_once(text, "import json\n", "import json\nimport os\n", name)
    anchor = "from rpent.robots.components.vla_facade_base import BaseVLAFacade\n"
    text = replace_once(text, anchor, anchor + "from robots.robotwin.visual_guidance import (\n    RECEIPT_KEY, mark_head_and_receipt, record_policy_input,\n)\n", name)
    text = replace_once(text, '    return {\n        "main_images": images[0][None],', '    images[0], receipt = mark_head_and_receipt(observation, images[0])\n    packed = {\n        "main_images": images[0][None],', name)
    anchor = '        "task_descriptions": [observation["task_language"]],\n    }\n'
    text = replace_once(text, anchor, anchor + '    if receipt is not None:\n        packed[RECEIPT_KEY] = receipt\n    return packed\n', name)
    text = replace_once(text, '        self.calls = 0\n', '        self.calls = 0\n        self.input_calls = 0\n        record_dir = os.environ.get("RPENT_PI05_INPUT_RECORD_DIR")\n        self.input_record_dir = Path(record_dir) if record_dir else None\n', name)
    anchor = '        inputs = {\n            key: torch.as_tensor(value, device="cuda:0")'
    replacement = '''        receipt = obs.get(RECEIPT_KEY)
        obs = {key: value for key, value in obs.items() if key != RECEIPT_KEY}
        self.input_calls += 1
        if self.input_record_dir is not None:
            record_policy_input(self.input_record_dir, self.input_calls, obs, receipt)
        inputs = {
            key: torch.as_tensor(value, device="cuda:0")'''
    text = replace_once(text, anchor, replacement, name)
    changes[name] = (old, text)

    name = "robots/robotwin/primitives.py"
    old = text = (repo / name).read_text(encoding="utf-8")
    anchor = "from rpent.tools import ToolResult, tool\n"
    text = replace_once(text, anchor, anchor + "from robots.robotwin.visual_guidance import attach_guidance\n", name)
    start, end = text.index("    def pi05_act("), text.index("    def _policy_act(")
    section = text[start:end]
    section = replace_once(section, "        prompt: str | None = None,\n", "        prompt: str | None = None,\n        instruction: str | None = None,\n        guidance: dict[str, Any] | None = None,\n", name)
    section = replace_once(
        section,
        '        """Run Sidney pi0.5 absolute QPOS14 chunks with the native task instruction. The optional prompt is recorded but never sent to the policy."""',
        '''        """Run QPOS14 H50/M10 with optional call-local visual guidance.

        instruction overrides the policy text for this call. guidance is
        {arm: left|right, grasp: [u,v]|null, release: [u,v]|null,
        frame_id: optional source-frame label}; coordinates are original
        head-image pixels. Grasp is a disc, release a plus; left is magenta,
        right cyan. Points stay fixed within this call. The legacy prompt
        argument remains log-only; omit instruction/guidance for old behavior.
        """''',
        name,
    )
    section = replace_once(section, '        return self._policy_act(chunks, use_length, prompt, "qpos")', '        return self._policy_act(\n            chunks, use_length, prompt, "qpos",\n            instruction=instruction, guidance=guidance,\n        )', name)
    text = text[:start] + section + text[end:]
    text = replace_once(text, '        self, chunks: int, use_length: int, prompt: str | None, action_type: str\n', '        self, chunks: int, use_length: int, prompt: str | None, action_type: str,\n        *, instruction: str | None = None, guidance: dict[str, Any] | None = None,\n', name)
    anchor = '            observation = self._build_lingbot_observation()\n            native_prompt = observation["task_language"]'
    replacement = '''            observation = self._build_lingbot_observation()
            observation = attach_guidance(
                observation, instruction=instruction, guidance=guidance,
            )
            native_prompt = observation["task_language"]'''
    text = replace_once(text, anchor, replacement, name)
    changes[name] = (old, text)

    name = "robots/robotwin/prompt_bundle.py"
    old = text = (repo / name).read_text(encoding="utf-8")
    text = replace_once(text, "from collections.abc import Mapping\n", "import os\nfrom collections.abc import Mapping\n", name)
    anchor = '    return prompt\n\n\ndef user_prompt('
    replacement = '''        guidance_mode = os.environ.get("RPENT_PI05_GUIDANCE_MODE", "legacy")
        if guidance_mode in ("language", "visual"):
            prompt["POLICY INSTRUCTION"] = (
                "Pass the complete current subtask instruction to pi05_act using "
                "instruction=, preserving the task's object identities and spatial "
                "relations. All robot motion in this run must come from pi05_act. "
                "Observe after each tool call and continue from the actual result."
            )
        if guidance_mode == "visual":
            prompt["VISUAL GUIDANCE"] = (
                "Observe the current original head RGB image. Select the acting "
                "arm, a grasp point on the target and a release point at the "
                "destination in that image's original pixel coordinates (u,v). "
                "Call pi05_act(instruction=..., guidance={arm: left|right, "
                "grasp: [u,v] or null, release: [u,v] or null}). The tool renders "
                "a grasp disc and release plus, magenta for left and cyan for "
                "right, on the head input actually sent to the policy. Reuse the "
                "original grasp and release coordinates in each H50 call for the same "
                "grasp-release substep, including the original grasp point after grasping. "
                "Select new points from the current observation only when starting or "
                "revising the substep. Keep the full instruction alongside the points. "
                "The legacy prompt= argument is log-only."
            )
    return prompt


def user_prompt('''
    text = replace_once(text, anchor, replacement, name)
    changes[name] = (old, text)
    changes["robots/robotwin/visual_guidance.py"] = ("", (HERE / "visual_guidance.py").read_text(encoding="utf-8"))
    changes["tests/unit_tests/robots/test_robotwin_guidance.py"] = ("", (HERE / "test_rpent_guidance.py").read_text(encoding="utf-8"))
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--apply", action="store_true")
    output.add_argument("--output-tree", type=Path)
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
        for name, (_, after) in changes.items():
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(after, encoding="utf-8")
    print(json.dumps({"files": list(changes), "written_to": str(destination) if destination else None}))


if __name__ == "__main__":
    main()
