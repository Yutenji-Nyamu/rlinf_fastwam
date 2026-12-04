"""Review the scoped native changes after normalizing line endings in memory."""
import difflib,json,subprocess
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
for repo,names in [('rpent',['robots/robotwin/agent_tools.py','robots/robotwin/rlinf_env.py']),('rpent-latest',['robots/robotwin/agent_tools.py'])]:
 for name in names:
  before=subprocess.check_output(['git','show','HEAD:'+name],cwd=B/repo).decode().replace('\r\n','\n')
  after=(B/repo/name).read_text();compile(after,name,'exec')
  print(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile=repo+'/'+name,tofile='current')),flush=True)
