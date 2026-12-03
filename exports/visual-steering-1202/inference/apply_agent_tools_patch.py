# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Add optional resident monitor/grounding tools to an already patched RPent branch."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).parent
    path = args.repo / "robots/robotwin/toolkit.py"
    text = path.read_text(encoding="utf-8")
    anchor = "        self.add_tool(self.render)\n"
    addition = '''        from os import environ

        if environ.get("RPENT_VISUAL_STAGE_TOOLS") == "1":
            from robots.robotwin.agent_tools import install_agent_tools

            grounder = None
            grounding_model = environ.get("RPENT_GROUNDING_MODEL")
            if grounding_model:
                from components.models.molmo.grounding_agent import GroundingAgent

                grounder = GroundingAgent(grounding_model)
            install_agent_tools(self, self._primitives, grounder=grounder)
'''
    if addition not in text:
        assert text.count(anchor) == 1, "RoboTwin tool registration anchor changed"
        text = text.replace(anchor, anchor + addition)
        path.write_text(text, encoding="utf-8")
    for source, target in (
        ("agent_tools.py", "robots/robotwin/agent_tools.py"),
        ("g2_monitor_example.py", "robots/robotwin/g2_monitor_example.py"),
        ("release_monitor_example.py", "robots/robotwin/release_monitor_example.py"),
        ("test_agent_tools.py", "tests/unit_tests/robots/robotwin/test_guided_stage_tools.py"),
    ):
        destination = args.repo / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((here / source).read_bytes())
    path = args.repo / "robots/robotwin/prompt_bundle.py"
    text = path.read_text(encoding="utf-8")
    system, user = text.split("\ndef user_prompt(", 1)
    if "from robots.robotwin.agent_tools import monitor_prompt" not in system:
        lines = system.splitlines(keepends=True)
        return_lines = [i for i, line in enumerate(lines) if line.strip() == "return prompt"]
        assert len(return_lines) == 1, "system prompt return anchor changed"
        i = return_lines[0]
        indent = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
        addition = [
            "from os import environ",
            'if environ.get("RPENT_VISUAL_STAGE_TOOLS") == "1" and (variables or {}).get(',
            '    "policy_backend", (variables or {}).get("vla_backend")',
            ') == "pi05":',
            "    from robots.robotwin.agent_tools import monitor_prompt",
            "    prompt = monitor_prompt(prompt)",
        ]
        lines[i:i] = [indent + line + "\n" for line in addition]
        path.write_text("".join(lines) + "\ndef user_prompt(" + user, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
