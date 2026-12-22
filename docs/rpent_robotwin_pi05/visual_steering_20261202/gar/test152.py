"""Check the second decision against the teacher at the real post-withdrawal state."""
from pathlib import Path
import json,sys,os
H=Path(__file__).resolve().parent
if sys.argv[1]=='check':
    import runmaterial147 as host
    host.env['PYTHONPATH']=str(host.g/'eval152')+':'+host.env['PYTHONPATH']
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4)as ex:
        result=list(ex.map(lambda n:host.call('test152.py',str(n)),range(5)))
    print('test',result,flush=True)
    assert not any(result)
    sys.exit(0)
sys.path.insert(0,str(H.parent/"eval152"))
import numpy as np
from cabinet_preview75 import api
from reactive142 import Preview
from verify148 import simulate,metrics
from split152 import fresh,repeat
sim=api()
items=sorted((d for f in H.glob('more152-*.json')for d in json.loads(f.read_bytes())if d['ticket']['route']=='regrasp'),key=lambda d:d['seed'])
r=items[int(sys.argv[2])]
k=r['seed'];v=Preview(sim,k)
with np.load(H/f'more152/{k}.npz')as z:
    past,tape=z['past'],z['tape']
v.ep,arm=v.restore([])
v.contact=sim['touched'](v.ep.task,[v.ep.task.object,v.ep.task.cabinet])
v.history=[v.sample()]
prefix=np.vstack([past,tape[:24]])
for c in prefix:
    v.ep.task.take_action(c.copy(),action_type='qpos')
    v.history.append(v.sample())
xyz=v.history[-1][:6].copy()
v.used=prefix
info=fresh(v,prefix,xyz,r['ticket']['axis'])
assert len(info['goals'])==3
diff=[]
for event in info['goals']:
    target=event['values'];a=event['offset'];i=event['slot']
    diff.append(float(abs(tape[23+i,a:a+len(target)]-target).max()))
assert tape[11,6]>.98
for c in tape[24:74]:
    v.ep.task.take_action(c.copy(),action_type='qpos')
    v.history.append(v.sample())
v.used=np.vstack((prefix,tape[24:74]))
actual=repeat(v,prefix,xyz,tape[24:74])
states=np.asarray(v.history[len(prefix)+1:])
assert actual==metrics(v.history[len(prefix)],states,tape[24:74])
row=dict(seed=k,goals_max_error=diff,open12=float(tape[11,6]),both_fingers=actual['contact_end']==3)
(H/f'test152-{k}.json').write_text(json.dumps(row))
print(row,flush=True)
os._exit(0)
