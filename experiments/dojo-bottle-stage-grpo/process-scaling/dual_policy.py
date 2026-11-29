"""Fixed noise and batch size, one frozen model, independent closed loops on two GPUs."""
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Client
from pathlib import Path
from threading import Lock
import json, sys, time

import numpy as np
import torch
from omegaconf import OmegaConf
from openpi.models.model import Observation
from rlinf.models.embodiment.openpi import get_model
from scaling_trial import save

def measure(root,deploy,gpus):
    model=get_model(OmegaConf.load(deploy/"config/formal.yaml").actor.model).cuda().eval()
    model.requires_grad_(False)
    lock=Lock()
    @torch.inference_mode()
    def act(packets, noise):
        with lock:
            t=time.monotonic()
            obs={k:torch.from_numpy(np.concatenate([p["obs"][k] for p in packets])) for k in ("states","main_images","wrist_images")}
            obs["task_descriptions"]=[x for p in packets for x in p["obs"]["task_descriptions"]]
            obs["extra_view_images"]=None
            inputs=model.input_transform(model.obs_processor(obs),transpose=False)
            packed=Observation.from_dict(model.precision_processor(inputs))
            pred=model.sample_actions(packed,noise=torch.from_numpy(noise).cuda(),mode="eval",compute_values=False)
            physical=model.output_transform({"actions":pred["actions"],"state":packed.state})["actions"].detach().float().cpu().numpy()
            return physical,time.monotonic()-t
    def evaluate(gpu):
        box=root/f"gpu{gpu}";limit=time.monotonic()+1000
        while not (box/"spec.json").is_file():
            if time.monotonic()>limit:raise TimeoutError("Paired simulator did not start")
            time.sleep(.2)
        spec=json.loads((box/"spec.json").read_text());n=spec["processes"];widths=spec.get("widths",[32//n]*n)
        lanes=[slice(sum(widths[:i]),sum(widths[:i+1])) for i in range(n)]
        key=Path(spec["key"]).read_bytes()
        def call(pair):
            i,msg=pair
            path=box/f"part{i}/env.sock"
            while True:
                try:connection=Client(str(path),family="AF_UNIX",authkey=key);break
                except (FileNotFoundError,ConnectionRefusedError):
                    if time.monotonic()>limit:raise
                    time.sleep(.2)
            with connection:
                connection.send(msg)
                if not connection.poll(700):raise TimeoutError(msg["op"])
                rsp=connection.recv()
                if not rsp["ok"]:raise RuntimeError(rsp)
                return rsp["value"]
        rng=np.random.default_rng(20261129)
        with ThreadPoolExecutor(n) as pool:
            def collect(messages):return list(pool.map(call,enumerate(messages)))
            collect([dict(op="describe",mode="train")]*n)
            ready=time.time()
            resets=[dict(op="reset",mode="train",group_size=1,layout_ids=list(range(32))[sl],request_id=2026112901) for sl in lanes]
            current=collect(resets)
            go=time.time()
            delivered=[x for p in current for x in p["audit"]["layout_ids"]]
            digests=[x for p in current for x in p["audit"]["layouts"]]
            prompts=[x for p in current for x in p["obs"]["task_descriptions"]]
            timeline=[];done=np.zeros(32,bool);success=done.copy()
            for q in range(14):
                actions,seconds=act(current,rng.standard_normal((32,50,32), dtype=np.float32))
                at=time.monotonic()
                current=collect([dict(op="step",mode="train",actions=actions[sl],capture_every_action=False) for sl in lanes])
                success |= np.concatenate([p["success"] for p in current])
                done |= np.concatenate([(p["terminations"]|p["truncations"]).any(axis=1) for p in current])
                timeline.append(dict(query=q+1,inference_s=seconds,env_s=time.monotonic()-at,done=int(done.sum()),success=int(success.sum())))
                save(box/"queries.json",timeline)
                if done.all():break
            end=time.time()
            if not done.all():raise RuntimeError("Incomplete 700-step evaluation")
            (box/"closing").touch()
            collect([dict(op="close",mode="train")]*n)
            rows=[r for i in range(n) for r in json.loads((box/f"part{i}/completed-waves.jsonl").read_text().splitlines()[-1])["rows"]]
            save(box/"result.json",dict(processes=n,begin=spec["start"],ready=ready,go=go,end=end,success=success.tolist(),delivered=delivered,layouts=digests,prompts=prompts,rows=rows,timeline=timeline))
    with ThreadPoolExecutor(len(gpus)) as pool:
        list(pool.map(evaluate,gpus))

if __name__=="__main__":
    root,deploy=map(Path,sys.argv[1:3])
    try:measure(root,deploy,list(map(int,sys.argv[3:])) or [5,6])
    except BaseException:
        (root/"failed").touch()
        raise
