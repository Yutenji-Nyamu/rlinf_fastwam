"""Let a resident robot tool use the episode's existing planner time budget."""
from __future__ import annotations
import argparse

def align_tool_timeout(argv, codex_module=None):
    parser=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    parser.add_argument('--planner-timeout-s',type=int,default=600)
    args,_=parser.parse_known_args(argv)
    if args.planner_timeout_s<=0:raise ValueError('Planner timeout must be positive')
    if codex_module is None:
        from rpent.planner import codex as codex_module
    original=codex_module._codex_mcp_config_overrides
    def config(**kwargs):
        values=list(original(**kwargs))
        if kwargs.get('mcp_url'):
            values=[v for v in values if not v.startswith('mcp_servers.rpent.tool_timeout_sec=')]
            values.append(f'mcp_servers.rpent.tool_timeout_sec={args.planner_timeout_s}')
        return values
    codex_module._codex_mcp_config_overrides=config
    return args.planner_timeout_s
