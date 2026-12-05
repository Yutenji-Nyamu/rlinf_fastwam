"""Run the existing RPent CLI with one short test instruction appended in memory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from robots.robotwin import robot_spec
from rpent.cli.main import main as rpent_main


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--smoke-prompt-file", type=Path,
        default=Path(__file__).with_name("agent_smoke_prompt.txt"),
    )
    args, remaining = parser.parse_known_args()
    # A monitor call may contain many H50 blocks. Use the already configured
    # episode budget instead of timing out while that robot tool is still active.
    from codex_runtime_budget import align_tool_timeout
    tool_budget=align_tool_timeout(remaining)
    print(f'RPent tool timeout aligned to planner budget: {tool_budget}s',flush=True)
    from agent_observation import install_compact_mcp_results,AGENT_OUTPUT_GUIDANCE
    install_compact_mcp_results()
    prompt = args.smoke_prompt_file.read_text(encoding="utf-8")
    original_system_prompt = robot_spec.system_prompt

    def system_prompt(variables=None):
        assembled = dict(original_system_prompt(variables))
        assembled["THIS INTEGRATION CHECK"] = prompt
        assembled['TOOL OUTPUT AND WAITING'] = AGENT_OUTPUT_GUIDANCE
        return assembled

    robot_spec.system_prompt = system_prompt
    sys.argv = [sys.argv[0], *remaining]
    return rpent_main()


if __name__ == "__main__":
    raise SystemExit(main())
