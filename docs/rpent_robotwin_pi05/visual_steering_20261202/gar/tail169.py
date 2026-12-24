"""Reobserve after the archived carry. Run the same 44k policy without a second target."""
from pathlib import Path
import sys,json,os,subprocess
M=Path(__file__).resolve().parent
G=M.parent
O=G/'carry169'
def run():
    import numpy as np,torch
    from openpi.models.model import Observation
    from omegaconf import OmegaConf
    from rlinf.models.embodiment.openpi import get_model
    from size_prompts import resolve_policy,load_policy_prompts
    from visible140 import install,render
    import gar_policy119 as policy
    assert not torch.cuda.is_available()
    torch.set_num_threads(5);torch.set_num_interop_threads(1)
    torch.manual_seed(150);os.environ['GAR_BUDGET']='4'
    checkpoint=Path(sys.argv[2])
    assert checkpoint.name=='global_step_44000' and checkpoint.parents[1].name=='gar152-one'
    norm=policy.configure(checkpoint)
    net=get_model(OmegaConf.load(policy.B/'training/config/sidney_sft_base.yaml').actor.model)
    install(net)
    load_policy_prompts(net,resolve_policy(checkpoint)[1])
    net.to('cpu').requires_grad_(False).eval()
    assert net.gar_mask_proj.weight.count_nonzero().item()
    with torch.inference_mode():
        for seed in (340,201,144):
            for j in range(3):
                p=G/'carry168'/f'{seed}-{j}.npz'
                with np.load(p)as z:
                    rgb=z['rgb'][-1].copy();state=z['q'][-1].astype(np.float32);task=json.loads(str(z['meta']))['task']
                x=dict(main_images=torch.from_numpy(rgb[0:1]),wrist_images=torch.from_numpy(rgb[None,1:]),
                       states=torch.from_numpy(state[None]),task_descriptions=[task],extra_view_images=None)
                obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(x),transpose=False)))
                images,masks,tokens,tm,s=net._preprocess_observation(obs,train=False)
                _,pad,kv=net._build_prefix_cache(images,masks,tokens,tm)
                goal=np.zeros((1,50,14),np.float32)
                bits=torch.zeros(goal.shape,dtype=torch.bool)
                target=torch.as_tensor(norm({'actions':goal})['actions'],dtype=torch.float32)
                noise=torch.randn((1,50,32),generator=torch.Generator().manual_seed(143),dtype=torch.float32)
                a=render(net,s,pad,kv,noise,target,bits)
                pred=net.output_transform({'actions':a,'state':obs.state})['actions'][0].cpu().numpy()[:50,:14].copy()
                assert np.isfinite(pred).all() and pred.shape==(50,14)
                dest=O/f'{seed}-{j}-tail.npz'
                with dest.with_suffix('.tmp').open('wb')as f:np.savez(f,commands=pred,noise=noise.numpy(),state=state)
                dest.with_suffix('.tmp').replace(dest)
                print('inference',seed,j,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='infer':run()
    else:
        from reply159 import B,py
        from run152 import JOBS
        O.mkdir(exist_ok=True)
        parts=[G/'eval148',G/'native141',B/'ops',B/'inference',B/'training',B/'rlinf',B/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar']
        env={**os.environ,'PYTHONPATH':os.pathsep.join(map(str,parts)),'CUDA_VISIBLE_DEVICES':'','JAX_PLATFORMS':'cpu','OMP_NUM_THREADS':'5','MKL_NUM_THREADS':'5','TOKENIZERS_PARALLELISM':'false','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','USE_TF':'0'}
        subprocess.run([py,'-Bu',__file__,'infer',JOBS/'gar152-one/checkpoints/global_step_44000'],cwd=B,env=env,check=True,timeout=1200)
        print('finished',flush=True)
