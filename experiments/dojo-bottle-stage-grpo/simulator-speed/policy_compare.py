"""Compare base policy actions from all replay starts, with identical Gaussian draws."""
import argparse
import json
from pathlib import Path
import numpy as np

def main():
    import torch
    from omegaconf import OmegaConf
    from openpi.models.model import Observation
    from rlinf.models.embodiment.openpi import get_model
    parser=argparse.ArgumentParser()
    parser.add_argument("config",type=Path)
    opt=parser.parse_args()
    root=Path(__file__).resolve().parent
    cfg=OmegaConf.load(opt.config)["actor"]["model"]
    model=get_model(cfg).eval().cuda()
    model.requires_grad_(False)
    gen=np.random.default_rng(1129)
    noises=[gen.standard_normal((32,50,32)).astype(np.float32) for _ in range(2)]
    def load_inputs(gpu,nproc):
        rows=[]
        for i in range(nproc):
            with np.load(root/f"gpu{gpu}/workers{nproc}/part{i}/initial-observation.npz",allow_pickle=False) as data:
                rows.append({k:data[k] for k in ("main_images","wrist_images","states","task_descriptions")})
        return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    @torch.inference_mode()
    def forward(data,noise):
        actions=[]
        for offset in range(0,32,8):
            sl=slice(offset,offset+8)
            raw={k:torch.from_numpy(data[k][sl]) for k in ("states","main_images","wrist_images")}
            raw["extra_view_images"]=None
            raw["task_descriptions"]=[str(v) for v in data["task_descriptions"][sl]]
            processed=model.input_transform(model.obs_processor(raw),transpose=False)
            sample=Observation.from_dict(model.precision_processor(processed))
            result=model.sample_actions(sample,noise=torch.from_numpy(noise[sl]).cuda(),mode="eval",compute_values=False)
            out=model.output_transform({"actions":result["actions"],"state":sample.state})["actions"]
            actions.append(out.detach().float().cpu().numpy())
        return np.concatenate(actions)
    results={}
    for gpu,nproc in ((5,1),(6,2),(6,1),(5,2)):
        results[f"g{gpu}-{nproc}"]=forward(load_inputs(gpu,nproc),noises[0])
    baseline=load_inputs(5,1)
    results["repeat"]=forward(baseline,noises[0])
    results["new_noise"]=forward(baseline,noises[1])
    def errors(a,b):
        diff=results[a].astype(float)-results[b]
        def metric(x):
            return {"rmse":float(np.sqrt(np.mean(x*x))),"p95_abs":float(np.quantile(abs(x),.95)),"max_abs":float(abs(x).max())}
        return {"joints_rad":metric(diff[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]]),
                "gripper":metric(diff[:,:,[6,13]]),"all":metric(diff),"first_action":metric(diff[:,0])}
    scores={f"{a} vs {b}":errors(a,b) for a,b in (("g5-1","g6-2"),("g6-1","g5-2"),("g5-1","g6-1"),("g6-2","g5-2"),("g5-1","repeat"),("g5-1","new_noise"))}
    np.savez_compressed(root/"policy-actions.npz",**results)
    (root/"policy.json").write_text(json.dumps({"episodes":32,"unique_layouts":4,"chunk":50,"microbatch":8,"base_policy":True,"comparisons":scores},indent=2))
if __name__=="__main__":
    main()
