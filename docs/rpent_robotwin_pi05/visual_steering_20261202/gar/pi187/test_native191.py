"""Run in the GAR client directory with its existing RPent observation. No inference."""
import json,tempfile,sys,unittest.mock as m
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,'.')
import guard190 as q
q.ready()
d=q.V/'pure188'
p=next(f for f in d.glob('*.query') if json.loads(f.read_bytes()).get('kind')=='native188')
b,t,h=q.read(p)
a={"progress":"check","call":{"sample_world_xyz":{"view":"head","pixels":[[0,0]]}}}
note={"type":"item.completed","item":{"type":"error","message":"diagnostic"}}
act={"type":"item.completed","item":{"type":"agent_message","text":json.dumps(a)}}
ok={"type":"turn.completed","usage":{"input_tokens":10}}
for i,(rc,items) in enumerate([(0,[note,act,ok]),(0,[act,ok]),(1,[act,ok]),(0,[note,ok]),(0,[act,act,ok]),(0,[act])]):
 raw=b"\n".join(json.dumps(o).encode()for o in items)
 with m.patch.object(q.engine.subprocess,"run",return_value=SimpleNamespace(returncode=rc,stdout=raw)), tempfile.TemporaryDirectory(dir=q.ROOT)as td:
  try:y=q.engine.execute(b,t,Path(td))
  except RuntimeError:assert i>1
  else:assert i<2 and y['answer']['call']['tool']=='sample_world_xyz'and y['stats']['usage']['input_tokens']==10
print('validated 6 message shapes, offline')
