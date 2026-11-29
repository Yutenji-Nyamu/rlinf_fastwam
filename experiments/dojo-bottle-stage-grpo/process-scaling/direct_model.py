"""Compare robot actions when only the camera input changes, using frozen pi0.5 and common noise."""
import base64,io,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from omegaconf import OmegaConf
from openpi.models.model import Observation
from rlinf.models.embodiment.openpi import get_model

ARMS=[0,1,2,3,4,5,7,8,9,10,11,12]
GRIPS=[6,13]
NAMES=("native","native_repeat","chunk","chunk_fabric")
KEYS=("states","main_images","wrist_images")

def main(root,formal):
    arrays={k:dict(np.load(root/k/"inputs.npz")) for k in NAMES}
    meta={k:json.loads((root/k/"result.json").read_text()) for k in NAMES}
    ref=meta["native"];ids=ref["layouts"];prompts=ref["prompts"]
    assert all(v["layout_digests"]==ref["layout_digests"] and v["prompts"]==prompts for v in meta.values())
    assert all(np.array_equal(arrays["native"]["tape"],v["tape"]) for v in arrays.values())
    model=get_model(OmegaConf.load(formal/"config/formal.yaml").actor.model).cuda().eval()
    model.requires_grad_(False)
    @torch.inference_mode()
    def policy(obs,noise,seed):
        batch={k:torch.from_numpy(np.ascontiguousarray(obs[k])) for k in KEYS}
        batch.update(task_descriptions=prompts,extra_view_images=None)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        inputs=model.input_transform(model.obs_processor(batch),transpose=False)
        packed=Observation.from_dict(model.precision_processor(inputs))
        pred=model.sample_actions(packed,noise=torch.from_numpy(noise).cuda(),mode="eval",compute_values=False)
        return model.output_transform({"actions":pred["actions"],"state":packed.state})["actions"].detach().float().cpu().numpy()
    cases=[];pictures={};actions={}
    def jpeg(a):
        im=Image.fromarray(a);im.thumbnail((260,180),Image.Resampling.LANCZOS)
        f=io.BytesIO();im.save(f,format="JPEG",quality=88)
        return base64.b64encode(f.getvalue()).decode()
    def small_views(obs,i):
        return [jpeg(a) for a in (obs["main_images"][i],obs["wrist_images"][i,0],obs["wrist_images"][i,1])]
    def delta_views(a,b,i):
        aa=[a["main_images"][i],*a["wrist_images"][i]]
        bb=[b["main_images"][i],*b["wrist_images"][i]]
        return [jpeg(np.clip(np.abs(x.astype(np.int16)-y.astype(np.int16))*4,0,255).astype(np.uint8)) for x,y in zip(aa,bb)]
    def camera_mae(a,b,i):
        return [float(np.mean(np.abs(x.astype(np.int16)-y.astype(np.int16)))) for x,y in zip([a["main_images"][i],*a["wrist_images"][i]],[b["main_images"][i],*b["wrist_images"][i]])]
    for step in (0,50,100,150,200):
        obs_by={k:{f:arrays[k][f"{step}-{f}"] for f in KEYS} for k in NAMES}
        obs=obs_by["native"];fast=obs_by["chunk"]
        seed=20261129+step
        noise=np.stack([np.random.default_rng([seed,q]).standard_normal((50,32),dtype=np.float32) for q in ids])
        other_noise=np.stack([np.random.default_rng([seed+1,q]).standard_normal((50,32),dtype=np.float32) for q in ids])
        configs={"native":(obs,noise),"identical":(obs,noise),"repeat_images":({**obs,"main_images":obs_by["native_repeat"]["main_images"],"wrist_images":obs_by["native_repeat"]["wrist_images"]},noise),
                 "chunk_images":({**obs,"main_images":fast["main_images"],"wrist_images":fast["wrist_images"]},noise),
                 "head_only":({**obs,"main_images":fast["main_images"]},noise),"wrists_only":({**obs,"wrist_images":fast["wrist_images"]},noise),
                 "state_only":({**obs,"states":fast["states"]},noise),"other_noise":(obs,other_noise),
                 "chunk_own":(fast,noise),"fabric_images":({**fast,"main_images":obs_by["chunk_fabric"]["main_images"],"wrist_images":obs_by["chunk_fabric"]["wrist_images"]},noise)}
        if step==200:
            for name,variant in (("still","chunk"),("dense_still","native")):
                updated={f:arrays[variant]["still3-"+f] for f in KEYS}
                configs[name]=({**obs_by[variant],"main_images":updated["main_images"],"wrist_images":updated["wrist_images"]},noise)
                obs_by[name]=updated
        pred={k:policy(o,n,seed) for k,(o,n) in configs.items()}
        for i,layout in enumerate(ids):
            key=f"{layout}-{step}"
            imgs={name:small_views(o,i) for name,o in obs_by.items()}
            imgs["delta"]=delta_views(obs,fast,i)
            imgs["delta_repeat"]=delta_views(obs,obs_by["native_repeat"],i)
            imgs["delta_fabric"]=delta_views(fast,obs_by["chunk_fabric"],i)
            if step==200:imgs["delta_still"]=delta_views(fast,obs_by["still"],i)
            pictures[key]=imgs
            angles={}
            for name,act in pred.items():
                anchor="chunk_own" if name in ("fabric_images","still") else "native"
                d=act[i]-pred[anchor][i]
                arms=np.degrees(d[:,ARMS])
                angles[name]={"arm_rms_deg":float(np.sqrt(np.mean(arms**2))),"first_arm_rms_deg":float(np.sqrt(np.mean(arms[0]**2))),"gripper_mae":float(np.mean(np.abs(d[:,GRIPS])))}
            def pos_diff(a,b,s1=str(step),s2=str(step)):
                pa=arrays[a][s1+"-poses"][i,:4,:3];pb=arrays[b][s2+"-poses"][i,:4,:3]
                return float(np.linalg.norm(pa-pb,axis=-1).max()*1000)
            row=dict(layout=layout,step=step,actions=angles,raw_rgb_mae={k:camera_mae(obs if k not in ("chunk_fabric","still") else fast,o,i) for k,o in obs_by.items()},max_bottle_pos_mm={"repeat":pos_diff("native","native_repeat"),"chunk":pos_diff("native","chunk"),"fabric":pos_diff("chunk","chunk_fabric")})
            if step==200:
                row["still_max_pos_mm"]=pos_diff("chunk","chunk",s2="still3")
                row["still_state_max_abs"]=float(np.max(np.abs(fast["states"][i]-arrays["chunk"]["still3-states"][i])))
                row["still_action_counter_same"]=bool(arrays["chunk"]["200-counts"][i]==arrays["chunk"]["still3-counts"][i])
            cases.append(row)
            actions[key]={k:np.round(v[i],5).tolist() for k,v in pred.items()}
        print("measured action step",step,flush=True)
    checks={}
    for k in NAMES:
        checks[k]={"episodes":meta[k]["bottles"],"fabric":meta[k]["fabric"],"update_usd":meta[k]["update_usd"],"per_action_reward_done_same":all(np.array_equal(arrays["native"][f"{s}-{f}"],arrays[k][f"{s}-{f}"]) for s in (50,100,150,200) for f in ("terminations","truncations","rewards"))}
    summary=dict(layouts=ids,steps=[0,50,100,150,200],gpu=ref["gpu"],records=cases,checks=checks)
    (root/"direct-summary.json").write_text(json.dumps(summary))
    (root/"visual-data.json").write_text(json.dumps(dict(cases=cases,images=pictures,actions=actions),separators=(",",":")))
    (root/"finished").touch()

if __name__=="__main__":main(*map(Path,sys.argv[1:3]))
