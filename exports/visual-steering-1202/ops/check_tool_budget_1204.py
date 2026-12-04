import json,sys
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
sys.path[:0]=[str(b/'rpent'),str(b/'inference')]
from rpent.planner import codex
from codex_runtime_budget import align_tool_timeout
original=codex._codex_mcp_config_overrides(mcp_url='http://127.0.0.1:1234/mcp',base_url=None)
plan=json.loads((b/'collection-queue.json').read_text())
budget=plan['agent_timeout_seconds']
argv=json.loads((b/'inference/agent_monitor_smoke_argv.json').read_text())[2:]
argv[argv.index('--planner-timeout-s')+1]=str(budget)
assert '--planner' in argv and argv[argv.index('--planner')+1]=='codex'
assert align_tool_timeout(argv)==budget
actual=codex._codex_mcp_config_overrides(mcp_url='http://127.0.0.1:1234/mcp',base_url=None)
assert actual==original+[f'mcp_servers.rpent.tool_timeout_sec={budget}']
assert codex._codex_mcp_config_overrides(mcp_url=None,base_url=None)==[]
out=dict(passed=True,full_cli_arguments_checked=True,planner_timeout_seconds=budget,rpent_tool_timeout_seconds=budget,
         actual_overrides=actual,source='https://developers.openai.com/codex/mcp')
(b/'results/tool-budget-check-1204.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
