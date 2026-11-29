"""Fixed evaluation layouts and per-layout Gaussian noise, with a separate native simulator."""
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

def main(formal, box, address, keyfile, checkpoint=None):
    case=json.loads((box/"case.json").read_text())
    seeds=case["lanes"]
    model=get_model(OmegaConf.load(formal/"config/formal.yaml").actor.model)
    if checkpoint is not None:
        weights=torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(weights, strict=True)
        del weights
    model=model.cuda().eval()
    model.requires_grad_(False)
    authkey=keyfile.read_bytes()
    def call(op,**data):
        deadline=time.monotonic()+160
        while True:
            try:c=Client(str(address),family="AF_UNIX",authkey=authkey); break
            except (FileNotFoundError,ConnectionRefusedError):
                if time.monotonic()>=deadline:raise
                time.sleep(.2)
        with c:
            c.send(dict(mode="eval",op=op,**data))
            if not c.poll(320):raise TimeoutError(op)
            reply=c.recv()
        if not reply["ok"]:raise RuntimeError(reply)
        return reply["value"]
    def save(name,data):
        dest=box/name
        temp=dest.with_suffix(".tmp")
        temp.write_text(json.dumps(data))
        temp.replace(dest)
    call("describe")
    first=time.time()
    packet=call("reset",layout_ids=seeds,group_size=1,request_id=2026112904)
    audit=packet["audit"]
    prompts=list(packet["obs"]["task_descriptions"])
    rngs=[np.random.default_rng([20261129,i]) for i in seeds]
    tic=time.time()
    observations={}
    with torch.inference_mode():
        for i in range(14):
            obs={k:torch.from_numpy(packet["obs"][k]) for k in ("states","main_images","wrist_images")}
            obs.update(task_descriptions=prompts,extra_view_images=None)
            inputs=model.input_transform(model.obs_processor(obs),transpose=False)
            packed=Observation.from_dict(model.precision_processor(inputs))
            noise=np.stack([r.standard_normal((50,32),dtype=np.float32) for r in rngs])
            pred=model.sample_actions(packed,noise=torch.from_numpy(noise).cuda(),mode="eval",compute_values=False)
            physical=model.output_transform({"actions":pred["actions"],"state":packed.state})["actions"].detach().float().cpu().numpy()
            if i in (0,1,3,6,10):
                prefix=str(i*50)+"-"
                for field in ("main_images","wrist_images","states"):
                    observations[prefix+field]=packet["obs"][field]
                observations[prefix+"actions"]=physical
                observations[prefix+"noise"]=noise
            packet=call("step",actions=physical,capture_every_action=False)
            save("queries.json",dict(query=i+1,step=list(map(int,packet["counts"])),success=int(np.sum(packet["success"]))))
            if (box/"completed-waves.jsonl").exists():
                break
    end=time.time()
    rows=json.loads((box/"completed-waves.jsonl").read_text().splitlines()[-1])["rows"]
    timing=json.loads((box/"timing.jsonl").read_text().splitlines()[-1])
    (box/"closing").touch()
    call("close")
    np.savez_compressed(box/"query-inputs-and-actions.npz", **observations)
    save("result.json",dict(label=case["label"],fast=case["fast"],gpu=case["gpu"],layouts=audit["layout_ids"],requested=audit["requested_layout_ids"],digests=audit["layouts"],prompts=prompts,reset_s=tic-first,act_s=end-tic,wall_s=end-case["start"],rows=rows,timing=timing))

if __name__=="__main__":
    main(*map(Path, sys.argv[1:]))
