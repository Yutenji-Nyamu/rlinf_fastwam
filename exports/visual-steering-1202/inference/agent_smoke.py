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
    prompt = args.smoke_prompt_file.read_text(encoding="utf-8")
    original_system_prompt = robot_spec.system_prompt

    def system_prompt(variables=None):
        assembled = dict(original_system_prompt(variables))
        assembled["THIS INTEGRATION CHECK"] = prompt
        return assembled

    robot_spec.system_prompt = system_prompt
    sys.argv = [sys.argv[0], *remaining]
    return rpent_main()


if __name__ == "__main__":
    raise SystemExit(main())
