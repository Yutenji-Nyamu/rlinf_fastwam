"""Exercise the actual GAR request packing and fixed B16 callback on CPU. No simulator or CUDA."""
from pathlib import Path
import os,sys
H=Path(__file__).resolve().parent
B=H.parents[3]
D=H.parent/'eval152'
sys.path[:0]=[str(D),str(B/'ops'),str(B/'inference'),str(B/'training'),str(B/'rlinf')]
if sys.argv[1]=='check':
    import runmaterial147 as host
    host.env.update(GAR_BUDGET='4',PYTHONPATH=str(D)+':'+host.env['PYTHONPATH'])
    sys.exit(host.call('cfgcheck152.py'))
from types import SimpleNamespace
import torch,numpy as np
from unittest.mock import patch
from size_policy_service import batched_pi05
import eval142_policy
from cfg152 import STYLES
from cabinet_policy73 import padded
key=batched_pi05.REQUEST_KEY
def predict(inputs,**kw):
    n=len(service.active_noise)
    batch,z=padded(inputs,service.active_noise)
    return service.original_sampler(batch,z)['actions'][:n],{}
model=SimpleNamespace(action_in_proj=torch.nn.Linear(32,2),predict_action_batch=predict)
service=SimpleNamespace(model=model,original_sampler=None,metrics=Path('cpu.json'))
def once(m,b,z,goals,bits):
    m.action_in_proj(z)
    assert m is model and z.shape in ((16,50,32),(4,50,32))
    if w>1:
        assert torch.equal(bits[:n],bits[n:2*n])and torch.equal(goals[:n],goals[n:2*n])
        assert torch.equal(b['states'][:n],b['states'][n:2*n])
    assert torch.all(bits[:n,11,6])
    value=torch.tensor([float(s.startswith('Style: ')) for s in b['task_descriptions'][:len(z)]])
    if bad and len(z)==4:value[n-1]+=1.
    return value[:,None,None].expand(len(z),50,14)
def invoke(items):
    service.active_noise=torch.randn(n,50,32)
    values,_=model.predict_action_batch(dict(states=torch.randn(n,14),main_images=torch.zeros(n,3,2,2),wrist_images=None,task_descriptions=['Open drawer.']*n))
    assert values.shape==(n,50,14) and torch.all(values==w)
    return [dict()for i in items]
bad=False
for ch,(style,w)in STYLES.items():
    for n in (1,4):
        rows=[{key:dict(gar=dict(budget=4,available=1,channel=ch,goals=[dict(slot=12,offset=6,role='clear_open',values=[1.0])]),task='put_object_cabinet')}for i in range(n)]
        with patch.object(eval142_policy,'once',once):
            replies=eval142_policy.run_fixed(service,rows,invoke,lambda x:x)
        assert all(r['gar_audit']['cfg']==w and r['gar_audit']['style']==style for r in replies)
print('passed',len(STYLES)*2)
service.metrics=Path('style-selection152/verify/batches.jsonl')
checked=0
for ch,(style,w)in STYLES.items():
    for n in (1,2,3,4):
        rows=[{key:dict(gar=dict(budget=4,available=1,channel=ch,goals=[dict(slot=12,offset=6,role='clear_open',values=[1.0])]),task='put_object_cabinet')}for i in range(n)]
        with patch.object(eval142_policy,'once',once):
            for step in range(26):
                replies=eval142_policy.run_fixed(service,rows,invoke,lambda x:x)
                for result in replies:
                    info=result['gar_audit']
                    eligible=n*(1+int(w>1))<=4
                    assert info['network_rows']==(4 if eligible and step>=24 else 16)
                    assert info['shadow4']==(eligible and step<24)
                    if info['shadow4']:assert info['width_match']
                checked+=1
# Force one changed row inside an otherwise valid batch. Execute the B16 answer and disable B4.
service.width152={}
ch=5;w=1.;n=3;bad=True
rows=[{key:dict(gar=dict(budget=4,available=1,channel=ch,goals=[dict(slot=12,offset=6,role='clear_open',values=[1.0])]),task='put_object_cabinet')}for i in range(n)]
with patch.object(eval142_policy,'once',once):
    for j in range(3):
        replies=eval142_policy.run_fixed(service,rows,invoke,lambda x:x)
        assert all(r['gar_audit']['network_rows']==16 and r['gar_audit']['shadow4']==(j==0)for r in replies)
print('width152',checked,'fallback passed')
