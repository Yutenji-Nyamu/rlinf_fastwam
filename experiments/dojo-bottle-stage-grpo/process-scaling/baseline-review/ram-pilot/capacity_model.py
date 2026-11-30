"""Compare 32 versus 64 observations through RLinf's actual OpenPI training-rollout entry point."""
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from rlinf.models.embodiment.openpi import get_model
from compare import load


@torch.inference_mode()
def run(formal, fresh, output):
    arrays = {k:[] for k in ("head","wrists","state","task_descriptions")}
    for _, path in sorted(load(fresh).values(), key=lambda item: str(item[1])):
        with np.load(path, allow_pickle=False) as data:
            for key in arrays:
                arrays[key].append(data[key])
    source = {k:np.concatenate(rows) for k,rows in arrays.items()}
    if len(source["head"]) != 32 or len(source["wrists"]) != 32:
        raise ValueError("Expected 32 three-camera observations from the four native layouts")
    model = get_model(OmegaConf.load(formal/"config/formal.yaml").actor.model).cuda().eval()
    model.requires_grad_(False)
    result = {"mode":"train", "widths":{}, "physical_gpu":6}
    for n in (32,64):
        indices = np.arange(n)%32
        inputs = dict(main_images=torch.from_numpy(source["head"][indices]),
                      wrist_images=torch.from_numpy(source["wrists"][indices]),
                      states=torch.from_numpy(source["state"][indices]),
                      task_descriptions=source["task_descriptions"][indices].tolist(),extra_view_images=None)
        row = {"latency_s":[]}
        result["widths"][n] = row
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            for rep in range(3):
                torch.manual_seed(20261130+rep)
                torch.cuda.synchronize()
                start = time.monotonic()
                actions, info = model.predict_action_batch(env_obs=inputs, mode="train")
                torch.cuda.synchronize()
                elapsed = time.monotonic()-start
                if rep:
                    row["latency_s"].append(elapsed)
                action = torch.as_tensor(actions)
                if action.shape[0] != n or not bool(torch.isfinite(action).all()):
                    raise RuntimeError("Unexpected training-rollout actions")
                row["action_shape"] = list(action.shape)
                del action, actions, info
            row["success"] = True
        except torch.cuda.OutOfMemoryError as err:
            row["success"] = False
            row["oom"] = str(err)[:300]
        row["max_allocated_gib"] = torch.cuda.max_memory_allocated()/2**30
        row["max_reserved_gib"] = torch.cuda.max_memory_reserved()/2**30
        free,total = torch.cuda.mem_get_info()
        row["physical_gpu_used_after_gib"] = (total-free)/2**30
        output.write_text(json.dumps(result))


if __name__ == "__main__":
    run(*(Path(arg) for arg in sys.argv[1:]))
