"""CPU-only check of the wrapper's factory binding; never invokes a planner."""

import json
import sys
from pathlib import Path

import agent_smoke
from rpent.cli.main import _build_argparser
from rpent.robots import get_robot_spec


def inspect_bound_prompt():
    spec = get_robot_spec("robotwin")
    parser = _build_argparser()
    spec.add_cli_args(parser, use_dashboard=False)
    argv = json.loads(Path(__file__).with_name("agent_smoke_argv.json").read_text())
    args = parser.parse_args(argv[2:])
    args.memory_profile = args.memory_profile or "hf"
    config = spec.parse_config(args)
    variables = {**config.prompt_vars, "output_dir": config.output_dir}
    actual = spec.prompts.render("system", variables=variables)
    user = spec.prompts.render("user", variables=variables)
    assert "Call pi05_act exactly once" in actual
    assert "chunks=1" in actual and "complete task instruction" in actual
    print(json.dumps({
        "factory": spec.prompts.system.__qualname__,
        "appended_prompt_key": "THIS INTEGRATION CHECK",
        "one_call_prompt_reached_robot_spec": True,
        "full_system_rendered": True,
        "system_chars": len(actual),
        "user_chars": len(user),
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "planner_invoked": False,
    }))
    return 0


agent_smoke.rpent_main = inspect_bound_prompt
sys.argv = [sys.argv[0]]
raise SystemExit(agent_smoke.main())
