"""CPU-only X186 update on two live windows. No files or shared tensors are mutated.

Launch in review146/x186 with the X venv and the keeper's X185_PREFIX.
Optional X185_KEEPER and X185_INODE values are checked by prefix186._attach.
"""
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  TOKENIZERS_PARALLELISM='false', OPENBLAS_NUM_THREADS='1', X186_EXTERNAL_PIN='1')
ROOT = Path(__file__).resolve().parent
sys.path[1:1] = [str(Path.home()/'gar183/xt'), str(ROOT.parent/'baseline183/src/xvla'),
                 str(ROOT.parent/'five182')]
sys.path.append(str(ROOT.parent/'x185'))

import numpy as np
import torch
from xdata import Windows, WEIGHTS, BATCH, STEPS
from xmodel import load
from joint186 import Joint, accumulate, labels_cpu, reader, fk185, save_parts, restore
from prefix186 import _attach
from train185 import optim_groups


def select(windows, source, keys):
    """One real rank-local handover and one scan window, with collaboration and guidance."""
    picks = {}
    bridge = source.bridge
    for step in range(999,1063):
        ids, state, target, mask, valid = windows.batch(step,0)
        idx = np.searchsorted(keys,ids)
        present = (idx<len(keys)) & (keys[np.minimum(idx,len(keys)-1)]==ids)
        current = bridge.current[ids]
        times = bridge.frame[current]
        begin,end = source.spans[bridge.episode[current]].T
        ok = present & (begin>0) & (end>times) & (begin<=times+valid.sum(1))
        ok &= (bridge.remaining[current]>=40) & mask.any((1,2))
        for j in np.flatnonzero(ok):
            task = int(bridge.task[current[j]])
            if task in (1,4) and task not in picks:
                picks[task] = (ids[j],idx[j],state[j],target[j],mask[j],valid[j],step)
        if len(picks)==2:
            return tuple(np.stack(v) for v in zip(picks[1],picks[4]))
    raise RuntimeError('no matching real handover and scan windows in retained prefix')


def main():
    started = time.monotonic()
    assert (BATCH,STEPS)==(256,30000)
    torch.set_num_threads(int(os.environ.get('X186_SMOKE_THREADS','4')))
    torch.manual_seed(186)
    path = Path(os.environ['X185_PREFIX'])
    os.environ.setdefault('X185_KEEPER',path.parent.parent.name)
    os.environ.setdefault('X185_INODE',str(path.stat().st_ino))
    proc,base = load(WEIGHTS)
    del base.vlm
    old, keys, _ = _attach(proc)
    source = reader(0)
    ids, slots, s, a, m, v, steps = select(Windows(),source,keys)
    assert np.array_equal(keys[slots],ids)
    # The real prefix is BF16. Convert only two rows for the CPU FP32 network.
    context = old.index_select(0,torch.from_numpy(slots)).float().split(100,1)
    assert all(t.isfinite().all() and t.abs().max()>0 for t in context)
    state,target,mask,valid = map(torch.from_numpy,(s,a,m,v))
    labels = tuple(map(torch.from_numpy,labels_cpu(source,ids)))
    start, spans, features, visible = labels
    coop = fk185.cooperation_mask(start,spans,valid)
    assert coop.any(1).all() and visible[:,1].all() and features.isfinite().all()
    assert features[visible].abs().max()>0 and not mask[~valid].any()
    raw = Joint(base,200).train()
    # Use the first fully warmed schedule point. The optimizer is scratch-only.
    opt = torch.optim.AdamW(optim_groups(raw),lr=1e-4,weight_decay=.01,betas=(.9,.95),foreach=False)
    for group in opt.param_groups:
        if group['name']=='soft_prompts':
            group['lr']=1e-5
    probes = {'mask':raw.mask_proj.weight,'block0':raw.tr.blocks[0].norm1.weight,
              'space':raw.space186.out.weight}
    before = {k:v.detach().clone() for k,v in probes.items()}
    print('CPU X186 rows',ids.tolist(),'slots',slots.tolist(),'ready_s',round(time.monotonic()-started,3),
          flush=True)
    tick = time.monotonic()
    parts = accumulate(raw,context,state,torch.randn_like(target),target,mask,valid,len(ids),labels,999)
    assert parts.shape==(5,) and parts.isfinite().all() and (parts>0).all()
    grad_norm = torch.nn.utils.clip_grad_norm_(raw.parameters(),1.,error_if_nonfinite=True)
    gradients = {k:float(p.grad.norm()) for k,p in probes.items()}
    assert all(np.isfinite(v) and v>0 for v in gradients.values())
    opt.step()
    changed = {k:float((p.detach()-before[k]).abs().max()) for k,p in probes.items()}
    assert all(np.isfinite(v) and v>0 for v in changed.values())
    update_s = time.monotonic()-tick
    # Validate the split keys in memory without serializing any checkpoint.
    ck = save_parts(raw)
    assert ck['space186'] and not any(k.startswith('space186.') for k in ck['model'])
    restore(raw,ck)
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(passed=True,device='cpu',precision='float32',tasks=[1,4],rows=ids.tolist(),
          rank0_updates=(steps+1).tolist(),schedule_update=1000,prefix_rows=len(keys),
          valid_actions=valid.sum(1).tolist(),cooperation=coop.sum(1).tolist(),
          guided_dims=mask.sum((1,2)).tolist(),visible=visible[:,:,0,0].tolist(),
          parts=dict(zip(('position','rotation','grip','relative_weighted','space_weighted'),parts.tolist())),
          norm=float(grad_norm),clipped_grad=gradients,max_update=changed,update_s=round(update_s,3),
          elapsed=round(time.monotonic()-started,3),wrote_checkpoint=False)),flush=True)


if __name__=='__main__':
    main()
