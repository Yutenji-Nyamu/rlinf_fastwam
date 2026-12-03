"""Read actual completed FP32-master checkpoint and Adam state on CPU."""
import collections,json,time,sys
from pathlib import Path
import torch
from omegaconf import OmegaConf
torch.set_num_threads(4)
b=Path.home()/'deployment-20261203/bottle-time256-fp32-56'
root=Path.home()/'results/bottle-time256-fp32-56/bottles-stage-grpo/checkpoints'
checkpoints=sorted(root.glob('global_step_*/dojo-complete.json'),key=lambda p:int(p.parent.name.split('_')[-1]))
assert checkpoints,'No completed new update yet'
cp=checkpoints[0].parent
weights=torch.load(cp/'actor/model_state_dict/full_weights.pt',map_location='cpu',mmap=True,weights_only=True)
sys.path.insert(0,str(b/'source'))
from rlinf.models.embodiment.openpi import get_model
# Compare with the actual OpenPI loader, including its original BF16 -> FP32
# casts on vision conv/norm tensors, rather than the pre-cast safetensors.
initial_model=get_model(OmegaConf.load(b/'config/formal.yaml').actor.model)
initial=initial_model.state_dict()
groups=collections.defaultdict(lambda:dict(tensors=0,numel=0,changed=0,bf16_visible_changed=0,max_delta=0.))
for name,value in weights.items():
    if 'gemma_expert.lm_head.' in name:component='unused_expert_head'
    elif 'gemma_expert' in name:component='action_expert'
    elif 'paligemma' in name:component='frozen_vlm'
    else:component='other_trainable'
    old=initial[name]
    group=groups[component+'/'+str(old.dtype)]
    group['tensors']+=1;group['numel']+=value.numel()
    if component=='frozen_vlm':
        assert torch.equal(value,old.to(value.dtype)),name
        continue
    assert value.dtype==torch.float32,(name,value.dtype)
    current=value.flatten();previous=old.flatten()
    for start in range(0,current.numel(),1000000):
        x,y=current[start:start+1000000],previous[start:start+1000000]
        group['changed']+=int((x!=y.float()).sum())
        group['bf16_visible_changed']+=int((x.bfloat16()!=y.bfloat16()).sum())
        group['max_delta']=max(group['max_delta'],float((x-y.float()).abs().max()))
for group in groups.values():group['changed_fraction']=group['changed']/group['numel']
optimizer=[]
for path in sorted((cp/'actor/local_shard_checkpoint').glob('checkpoint_rank_*.pt')):
    obj=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
    dtypes=collections.Counter();steps=set();finite=True
    def walk(v,key=''):
        global finite
        if isinstance(v,torch.Tensor):
            if key in ('exp_avg','exp_avg_sq'):
                assert v.dtype==torch.float32,(key,v.dtype)
                assert torch.isfinite(v).all()
                dtypes[key+'/'+str(v.dtype)]+=v.numel()
            elif key=='step':steps.add(float(v))
        elif isinstance(v,dict):
            for k,w in v.items():walk(w,str(k))
        elif isinstance(v,(tuple,list)):
            for w in v:walk(w,key)
    walk(obj['optimizers'])
    # FSDP includes the unused expert lm_head with a zero-step, zero-moment state.
    inactive=0
    for state in obj['optimizers']['state'].values():
        if float(state.get('step',0))==0:
            assert torch.count_nonzero(state['exp_avg'])==0
            assert torch.count_nonzero(state['exp_avg_sq'])==0
            inactive+=state['exp_avg'].numel()
    assert dtypes and 2. in steps and steps<={0.,2.},(dtypes,steps)
    optimizer.append(dict(rank_file=path.name,moment_numel=dict(dtypes),steps=sorted(steps),finite=True,
                          zero_step_numel=inactive))
assert len(optimizer)==2 and not torch.cuda.is_initialized()
assert sum(v['zero_step_numel'] for v in optimizer)==sum(v['numel'] for k,v in groups.items() if k.startswith('unused_expert_head/'))
result=dict(time=time.time(),checkpoint=str(cp),complete=json.loads((cp/'dojo-complete.json').read_text()),
            groups=dict(groups),optimizer=optimizer,frozen_vlm_exact=True,cuda_initialized=False,
            config_diff=json.loads((b/'config-diff.json').read_text()))
(b/'first-update-verified.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
