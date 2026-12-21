"""Load a guided checkpoint on CPU and test the adapter against an archived first observation."""
import os
import json
from pathlib import Path
import sys
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import torch

import gar_policy119 as old
from eval142_policy import once,run_fixed,adapt
import resident141
from cabinet_policy73 import padded
from openpi.models.model import Observation
from omegaconf import OmegaConf
from rlinf.models.embodiment.openpi import get_model
from size_prompts import load_policy_prompts,resolve_policy
from visible140 import install,render

def probe(root,raw_parent=False,checkpoint=None):
    assert not torch.cuda.is_available()
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    torch.set_num_interop_threads(1)
    torch.manual_seed(142)
    d=root/'guided-selection'
    spec=next(s for s in json.loads((d/'candidates.json').read_bytes())if s['step']==44000 and s['budget']==4)
    cp=Path(spec['checkpoint']) if checkpoint is None else checkpoint
    if checkpoint is not None:
        assert not raw_parent and cp.parents[1].name=='gar142-one'
        meta=json.loads((cp/'size_policy.json').read_bytes())
        assert meta['step']==int(cp.name[12:]) and meta['gar_guided']
    norm=old.configure(cp)
    net=get_model(OmegaConf.load(old.B/'training/config/sidney_sft_base.yaml').actor.model)
    if raw_parent:
        parent=json.loads((root/'raw-selection/candidates.json').read_bytes())[0]
        assert parent['step']==50000
        load_policy_prompts(net,resolve_policy(Path(parent['checkpoint']))[1])
        install(net)
    else:
        install(net)
        load_policy_prompts(net,resolve_policy(cp)[1])
    net.to('cpu').requires_grad_(False).eval()
    folder=d/'rollouts'/spec['label']/'formal/A/seed-553'
    r=json.loads((folder/'chunks.jsonl').read_bytes().splitlines()[0])
    with np.load(folder/'input-0000.npz')as f:
        a=lambda k:torch.from_numpy(f[k])[None]
        inputs=dict(main_images=a('model_head'),wrist_images=a('wrists'),states=a('state'),
                    task_descriptions=[r['instruction']],extra_view_images=None)
    z=torch.randn((1,50,32),dtype=torch.float32)
    request=dict(task='put_object_cabinet',gar=r['gar'],seed=553,call=1,noise_seed=r['noise_seed'])
    os.environ['GAR_BUDGET']='4'
    raw,known,_=old.unpack([request])
    goals=torch.as_tensor(norm({'actions':raw})['actions'],dtype=torch.float32)
    obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(inputs),transpose=False)))
    with torch.inference_mode():
        target=once(net,obs,z,goals,torch.as_tensor(known))
        free=once(net,obs,z,goals,torch.zeros_like(torch.as_tensor(known)))
        object.__setattr__(net.config,'num_steps',1)
        ref=net.sample_actions(obs,noise=z.clone(),mode='eval',compute_values=False)['actions']
        free_error=float((free-ref).abs().max())
        assert free_error<1e-5
        expected=net.output_transform({'actions':target,'state':obs.state})['actions']
        outcome={'model_step':(50000 if raw_parent else int(cp.name[12:])),
                 'initial_observation':'guided-44k-k4','seed':553,'free_vs_M1':free_error,
                 'changed':int((target[...,:14][known]!=goals[known]).sum()),'known':int(known.sum())}
        print('SMALL',outcome,flush=True)
        if raw_parent:
            assert not net.gar_mask_proj.weight.any()
            print('RAW142',json.dumps(outcome),flush=True)
            return
        service=SimpleNamespace(model=net,original_sampler=net.sample_actions)
        original=net.predict_action_batch
        packed,noise=padded(inputs,z)
        def fixed():
            y,extra=original(packed,mode='eval',compute_values=False)
            return y[:1],extra
        def sample(observation,**kw):
            return service.original_sampler(observation,noise=noise,**kw)
        def process(rows):
            actions,_=net.predict_action_batch()
            return [dict(action=actions[0].numpy())]
        with patch.object(net,'predict_action_batch',fixed),patch.object(net,'sample_actions',sample):
            ans=run_fixed(service,[{'_collection_request':request}],process,norm)[0]
        diff=float(np.max(abs(expected[0].numpy()-ans['action'])))
        outcome.update(receipt=ans['gar_audit'],B16_vs_B1_max=diff)
        assert ans['gar_audit']['steps']==1 and ans['gar_audit']['known_max_abs']>1e-5
        assert np.isfinite(ans['action']).all() and diff<.1
        print('REAL142',json.dumps(outcome),flush=True)


if __name__=='__main__':
    checkpoint=Path(sys.argv[sys.argv.index('--checkpoint')+1]) if '--checkpoint' in sys.argv else None
    probe(Path(sys.argv[1]),'--raw' in sys.argv,checkpoint)
