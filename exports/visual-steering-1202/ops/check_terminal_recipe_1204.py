"""CPU regression for the actual source's terminal score and GRPO broadcast."""
import ast,json,sys,time
from pathlib import Path
import torch
from omegaconf import OmegaConf
NEW=Path('/home/chenyiteng/deployment-20261204/bottle-terminal-fp32-56')

def function(path,name):
    tree=ast.parse(path.read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    node.decorator_list=[]
    scope={'torch':torch}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),scope)
    return scope[name]

score=function(NEW/'source/rlinf/algorithms/utils.py','calculate_scores')
adv=function(NEW/'source/rlinf/algorithms/advantages.py','compute_grpo_advantages')
rewards=torch.zeros(4,8);dones=torch.zeros(5,8,dtype=torch.bool);mask=torch.ones(4,8)
rewards[1,0]=1;dones[2:,0]=True;mask[2:,0]=0
rewards[3,3]=1;dones[4,:]=True
out=score(rewards,dones,batch_size=8,n_steps=4,group_size=8)
assert out['rewards'].tolist()==[[1.,0.,0.,1.,0.,0.,0.,0.]]
a,_=adv(out['rewards'],mask,8)
assert a[0,0]>0 and a[0,1]<0 and a[0,3]>0
assert torch.equal(a[0,:],a[1,:]) and a[2:,0].eq(0).all()
assert torch.equal(a[0,1:],a[-1,1:])
zero,_=adv(torch.zeros(1,8),mask,8);assert zero.eq(0).all()
cfg=OmegaConf.load(NEW/'config/formal.yaml')
assert cfg.algorithm.advantage_mode=='trajectory' and cfg.runner.resume_dir is None
assert cfg.actor.optim.lr==5e-6 and cfg.actor.fsdp_config.fp32_master_native
for gpu in (5,6):assert json.loads((NEW/f'native-g{gpu}.json').read_text())['training_reward']=='binary'
out=dict(time=time.time(),passed=True,checks=['binary success scores','same trajectory advantage on valid steps',
    'post-terminal zero mask','all-failure group zero advantage','original FP32/LR and fresh initialization'],
    score=[1,0,0,1,0,0,0,0])
(NEW/'cpu-terminal-check.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
