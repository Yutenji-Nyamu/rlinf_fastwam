"""Read-only CPU audit of actual GRPO update precision and actor batching."""
import collections, hashlib, json, time
from pathlib import Path
import torch

torch.set_num_threads(4)
base = Path.home() / 'deployment-20261201/bottle-time256-56'
source = base / 'source'
out = {'time': time.time(), 'files': {}}
receipt = Path('/data/chenyiteng/deployment-20261202/visual-steering56/results/grpo-precision-audit.json')
def record(): receipt.write_text(json.dumps(out,separators=(',',':')))
for rel in [
    'rlinf/models/embodiment/openpi/__init__.py',
    'rlinf/models/embodiment/openpi/openpi_action_model.py',
    'rlinf/workers/actor/embodied_fsdp_actor_worker.py',
    'rlinf/hybrid_engines/fsdp/optim.py',
]:
    p = source / rel
    if p.is_file():
        out['files'][rel] = {'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'text': p.read_text()}
root = Path('/home/chenyiteng/results/bottle-time256-56/bottles-stage-grpo/checkpoints')
paths = sorted((p.parent for p in root.glob('global_step_*/dojo-complete.json')), key=lambda p: int(p.name.split('_')[-1]))
out['available_checkpoints'] = [p.name for p in paths]
latest = paths[-1]
out['latest'] = str(latest)
out['files_under_checkpoint'] = [str(p.relative_to(latest)) for p in latest.rglob('*') if p.is_file()]
weights = torch.load(latest / 'actor/model_state_dict/full_weights.pt', map_location='cpu', mmap=True, weights_only=True)
out['tensor_dtypes'] = {k: [str(v.dtype), list(v.shape)] for k,v in weights.items()}
record()
comparison = [(p.name,p/'actor/model_state_dict/full_weights.pt') for p in paths[:-1][-1:]]
best_root = Path('/data2/chenyiteng/grpo-best')
out['best_candidates'] = [str(p) for p in best_root.glob('*/global_step_70/actor/model_state_dict/full_weights.pt')]
comparison += [('best70',Path(p)) for p in out['best_candidates']]
comparison += [('initial',Path('/data/chenyiteng/models/rlinf-native/dojo-pi05-arx-x5-seed1-59999-pytorch/model.safetensors'))]
for name, p in comparison:
    if not p.is_file():
        continue
    if p.suffix == '.safetensors':
        from safetensors.torch import load_file
        old = load_file(p,device='cpu')
    else:
        old = torch.load(p, map_location='cpu', mmap=True, weights_only=True)
    groups = collections.defaultdict(lambda: dict(tensors=0, numel=0, changed=0, sum_abs_delta=0., max_abs_delta=0.))
    for k, a in weights.items():
        if 'gemma_expert.lm_head.' in k: component = 'expert_unused_lm_head'
        elif 'gemma_expert' in k: component = 'action_expert'
        elif 'paligemma' in k: component = 'vlm'
        else: component = 'other'
        if k not in old: continue
        b = old[k]
        g = groups[component + '/' + str(a.dtype)]
        g['tensors'] += 1; g['numel'] += a.numel()
        if component == 'vlm':
            g['comparison_skipped'] = 'Frozen VLM; actual freeze implementation recorded separately.'
            continue
        av = a.reshape(-1); bv = b.reshape(-1)
        for start in range(0, av.numel(), 1_000_000):
            x,y = av[start:start+1_000_000],bv[start:start+1_000_000]
            g['changed'] += int((x!=y).sum())
            delta = (x.float()-y.float()).abs()
            g['sum_abs_delta'] += float(delta.sum())
            g['max_abs_delta'] = max(g['max_abs_delta'],float(delta.max()))
        if component=='action_expert' and a.dtype==torch.bfloat16:
            n = int((a.abs().float()>=2**-9).sum())
            g['elements_bf16_spacing_at_least_2_pow_minus16'] = g.get('elements_bf16_spacing_at_least_2_pow_minus16',0)+n
    for g in groups.values():
        if 'comparison_skipped' not in g: g['changed_fraction'] = g['changed']/g['numel']
    out.setdefault('checkpoint_diffs', {})[name + '_to_' + latest.name] = groups
    record()
    del old
# Inspect optimizer tensor metadata without constructing a model or CUDA context.
shards = [p for p in latest.rglob('*.pt') if p.name != 'full_weights.pt']
out['optimizer_shards'] = {}
for p in shards[:1]:
    obj = torch.load(p, map_location='cpu', mmap=True, weights_only=False)
    counts = collections.Counter(); nums = collections.Counter(); examples = []
    def walk(v, path):
        if isinstance(v, torch.Tensor):
            key = path.split('.')[-1] + '/' + str(v.dtype)
            counts[key] += 1; nums[key] += v.numel()
            if len(examples)<12: examples.append([path,str(v.dtype),list(v.shape)])
        elif isinstance(v,dict):
            for k,w in v.items(): walk(w, path+'.'+str(k))
        elif isinstance(v,(tuple,list)):
            for i,w in enumerate(v): walk(w,path+'.'+str(i))
    walk(obj,'root')
    out['optimizer_shards'][str(p.relative_to(latest))] = {'root_keys':list(obj) if isinstance(obj,dict) else str(type(obj)), 'tensor_counts':dict(counts),'tensor_numel':dict(nums),'examples':examples}
    def optim_meta(v):
        if isinstance(v,dict) and 'state' in v and 'param_groups' in v:
            return {'param_groups':[{k:w for k,w in g.items() if k!='params'} for g in v['param_groups']],
                    'state_entries':len(v['state']), 'first_keys':[str(k) for k in list(v['state'])[:8]],
                    'step_values':sorted(set(float(s['step']) for s in v['state'].values() if 'step' in s))}
        if isinstance(v,dict): return {str(k):optim_meta(w) for k,w in v.items()}
        if isinstance(v,(tuple,list)): return [optim_meta(w) for w in v]
        return str(type(v))
    out['optimizer_metadata'] = optim_meta(obj['optimizers'])
record()
print(json.dumps({'receipt':str(receipt),'latest':out['latest'],'comparisons':list(out.get('checkpoint_diffs',{}))}))
