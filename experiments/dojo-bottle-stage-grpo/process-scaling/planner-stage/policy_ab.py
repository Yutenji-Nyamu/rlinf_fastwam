"""Frozen-policy evaluation and paired action replay with the same layout-specific noise."""
from multiprocessing.connection import Client
from pathlib import Path
import json
import sys
import time
import numpy as np
import torch
from omegaconf import OmegaConf
from openpi.models.model import Observation
from rlinf.models.embodiment.openpi import get_model

def dump(path,value):
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(value))
    tmp.replace(path)

def main(formal,box,address,keyfile):
    case=json.loads((box/"case.json").read_bytes())
    lanes=case["lanes"]
    mask=np.arange(len(lanes)) < len(lanes)//2
    if case["gpu"]==6:
        mask=~mask
    fixed=np.flatnonzero(mask)
    base=Path(case["baseline"])
    reference=case["variant"]=="base"
    model=get_model(OmegaConf.load(formal/"config/formal.yaml").actor.model).cuda().eval()
    model.requires_grad_(False)
    rngs=[np.random.default_rng([20261129,i]) for i in lanes]
    key=keyfile.read_bytes()
    def call(op,**args):
        until=time.monotonic()+235
        while True:
            try:
                client=Client(str(address),family="AF_UNIX",authkey=key)
                break
            except (FileNotFoundError,ConnectionRefusedError):
                if time.monotonic()>until: raise
                time.sleep(.25)
        with client:
            client.send(dict(op=op,mode="eval",**args))
            if not client.poll(360): raise TimeoutError(op)
            reply=client.recv()
            if not reply["ok"]: raise RuntimeError(reply)
            return reply["value"]
    def policy(sample,noise,prompts):
        inp={k:torch.from_numpy(sample[k]) for k in ("states","main_images","wrist_images")}
        inp.update(task_descriptions=prompts,extra_view_images=None)
        packed=Observation.from_dict(model.precision_processor(model.input_transform(model.obs_processor(inp),transpose=False)))
        y=model.sample_actions(packed,noise=torch.from_numpy(noise).cuda(),mode="eval",compute_values=False)
        return model.output_transform({"actions":y["actions"],"state":packed.state})["actions"].detach().float().cpu().numpy()
    call("describe")
    start=time.time()
    p=call("reset",layout_ids=lanes,group_size=1,request_id=2026113001)
    actual=p["audit"]["layout_ids"]
    digests=p["audit"]["layouts"]
    prompts=list(p["obs"]["task_descriptions"])
    if actual!=lanes: raise RuntimeError(f"layout replacement {actual}")
    after=time.time()
    active=np.ones(len(lanes),dtype=bool)
    diffs=[]
    chunks=[]
    arm=[0,1,2,3,4,5,7,8,9,10,11,12]
    grip=[6,13]
    with torch.inference_mode():
        for i in range(14):
            obs=p["obs"]
            noise=np.stack([r.standard_normal((50,32),dtype=np.float32) for r in rngs])
            proposed=policy(obs,noise,prompts)
            executed=proposed.copy()
            if i in (0,3):
                from PIL import Image
                lane=int(fixed[0])
                images=[obs["main_images"][lane],*obs["wrist_images"][lane]]
                sheet=Image.new("RGB",(480,120))
                for j,frame in enumerate(images):
                    pic=Image.fromarray(np.asarray(frame,dtype=np.uint8)).convert("RGB")
                    pic.thumbnail((160,120))
                    sheet.paste(pic,(j*160+(160-pic.width)//2,(120-pic.height)//2))
                sheet.save(box/f"cameras-q{i}.jpg",quality=90)
            tape=base/f"actions-{i}.npy"
            subsample=i in (0,1,3,6,10)
            frames=base/f"observation-{i}.npz"
            if reference:
                np.save(tape,proposed)
                if subsample:
                    np.savez(frames,states=obs["states"],main_images=obs["main_images"][fixed],wrist_images=obs["wrist_images"][fixed],active=active,actions=proposed)
            elif tape.is_file():
                executed[fixed]=np.load(tape)[fixed]
                if subsample and frames.is_file():
                    with np.load(frames) as saved:
                        selected=active[fixed] & saved["active"][fixed]
                        acts=proposed[fixed]-saved["actions"][fixed]
                        original_state=saved["states"]
                        swap=dict(obs,states=original_state)
                        isolated=policy(swap,noise,prompts)[fixed]-saved["actions"][fixed]
                        for j in np.flatnonzero(selected):
                            lane=int(fixed[j])
                            head=np.abs(obs["main_images"][lane].astype(np.int16)-saved["main_images"][j])
                            wrists=np.abs(obs["wrist_images"][lane].astype(np.int16)-saved["wrist_images"][j])
                            diffs.append(dict(q=i,lane=lane,state=float(np.max(np.abs(obs["states"][lane]-original_state[lane]))),
                                rgb=[float(head.mean()),float(wrists[0].mean()),float(wrists[1].mean())],
                                arm_deg=float(np.rad2deg(np.sqrt(np.mean(np.square(acts[j][:,arm]))))),
                                image_arm_deg=float(np.rad2deg(np.sqrt(np.mean(np.square(isolated[j][:,arm]))))),
                                jaw=float(np.mean(np.abs(acts[j][:,grip])))))
            else:
                if active[fixed].any():
                    raise RuntimeError("fixed replay outlasted its action tape")
            tick=time.perf_counter()
            p=call("step",actions=executed,capture_every_action=False)
            chunks.append(time.perf_counter()-tick)
            ends=np.asarray(p["terminations"]).reshape(len(lanes),-1).any(1)|np.asarray(p["truncations"]).reshape(len(lanes),-1).any(1)
            active &= ~ends
            dump(box/"queries.json",dict(query=i+1,success=int(np.sum(p["success"]))))
            if (box/"completed-waves.jsonl").exists(): break
    end=time.time()
    rows=json.loads((box/"completed-waves.jsonl").read_text().splitlines()[-1])["rows"]
    timing=json.loads((box/"timing.jsonl").read_text().splitlines()[-1])
    dump(box/"result.json",dict(variant=case["variant"],gpu=case["gpu"],fixed=fixed.tolist(),layouts=actual,digests=digests,
         reset_s=after-start,act_s=end-after,wall_s=end-case["start"],chunks=chunks,rows=rows,timing=timing,diffs=diffs))
    (box/"closing").touch()
    call("close")

if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
