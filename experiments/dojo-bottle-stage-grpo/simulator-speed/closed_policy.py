"""Closed-loop paired check using the frozen Dojo policy and the native environment RPC."""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Client
from pathlib import Path
from trial import put

import numpy as np

def run(base, deployment):
    import torch
    from omegaconf import OmegaConf
    from openpi.models.model import Observation
    from rlinf.models.embodiment.openpi import get_model
    config = OmegaConf.load(deployment / "config/formal.yaml")["actor"]["model"]
    model = get_model(config).cuda().eval()
    model.requires_grad_(False)
    spec = json.loads((base / "spec.json").read_text())
    nproc = spec["processes"]
    key = Path(spec["key"]).read_bytes()
    size = 32 // nproc
    rng = np.random.default_rng(20261129)
    folder = [base / f"part{i}" for i in range(nproc)]
    @torch.inference_mode()
    def act(packets, noise):
        obs = {k: torch.from_numpy(np.concatenate([row["obs"][k] for row in packets]))
               for k in ("main_images", "wrist_images", "states")}
        obs["task_descriptions"] = [item for row in packets for item in row["obs"]["task_descriptions"]]
        obs["extra_view_images"] = None
        inputs = model.input_transform(model.obs_processor(obs), transpose=False)
        packed = Observation.from_dict(model.precision_processor(inputs))
        pred = model.sample_actions(packed, noise=torch.from_numpy(noise).cuda(), mode="eval", compute_values=False)
        output = model.output_transform({"actions": pred["actions"], "state": packed.state})
        return output["actions"].detach().float().cpu().numpy()
    def send(i,request):
        socket=str(folder[i]/"env.sock")
        deadline=time.monotonic()+300
        while True:
            try:
                connection=Client(socket,family="AF_UNIX",authkey=key)
                break
            except (FileNotFoundError,ConnectionRefusedError):
                if time.monotonic()>=deadline: raise
                time.sleep(.2)
        with connection:
            connection.send(request)
            if not connection.poll(700): raise TimeoutError(request["op"])
            reply=connection.recv()
        if not reply.get("ok"): raise RuntimeError(str(reply)[:1000])
        return reply["value"]
    with ThreadPoolExecutor(nproc) as pool:
        def collect(messages):
            return list(pool.map(send,range(nproc),messages))
        ids=list(range(32))
        t=time.monotonic()
        packets=collect([dict(op="reset",mode="train",group_size=1,layout_ids=ids[i*size:(i+1)*size],request_id=2026112901) for i in range(nproc)])
        reset_seconds=time.monotonic()-t
        digests=sum([p["audit"]["layouts"] for p in packets],[])
        delivered=sum([p["audit"]["layout_ids"] for p in packets],[])
        prompts=sum([list(p["obs"]["task_descriptions"]) for p in packets],[])
        timeline = []
        elapsed = np.zeros(32, int)
        success = np.zeros(32, bool)
        done = np.zeros(32, bool)
        t=time.monotonic()
        for q in range(14):
            noise=rng.standard_normal((32,50,32),dtype=np.float32)
            tick=time.monotonic()
            actions=act(packets,noise)
            inference=time.monotonic()-tick
            packets=collect([dict(op="step",mode="train",actions=actions[i*size:(i+1)*size],capture_every_action=False) for i in range(nproc)])
            elapsed=np.concatenate([np.asarray(p['counts']) for p in packets])
            success |= np.concatenate([np.asarray(p['success']) for p in packets])
            done |= np.concatenate([(p['terminations']|p['truncations']).any(axis=1) for p in packets])
            timeline.append({"query":q+1,"inference_s":inference,"wall_s":time.monotonic()-tick,"success":int(success.sum()),"done":int(done.sum())})
            put(base/"queries.json", timeline)
            if done.all():
                break
        wall=time.monotonic()-t
        if not done.all():
            raise RuntimeError("Incomplete native episodes at 700")
        collect([{"op":"close","mode":"train"} for i in range(nproc)])
    rows=sum([json.loads((box/"completed-waves.jsonl").read_text().splitlines()[-1])["rows"] for box in folder],[])
    put(base/"result.json", {"frozen":True,"training_renderer":True,"layouts":digests,"delivered":delivered,"prompts":prompts,"success":success.tolist(),"steps":elapsed.tolist(),"rows":rows,"closed_loop_s":wall,"reset_s_after_model_load":reset_seconds,"timeline":timeline})
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("deployment", type=Path)
    args = parser.parse_args()
    run(args.base, args.deployment)
