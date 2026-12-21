"""Build immutable per-draw N10 targets. Two independent ranks; deterministic restart."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from omegaconf import OmegaConf
import torch
import numpy as np
import size_pools
from targets140 import (sha, recipe, on_device, TEACHER, get_model, resolve_policy,
                        load_policy_prompts, row_keys, digest)
from endpoint141_plan import MICRO, PACK, make_schedule, token, grouped, noise, rows, summary

class Frames(size_pools.SequentialFrames):
    def __init__(self, *args, ids, **kwargs):
        super().__init__(*args, **kwargs)
        self.ids = ids

    def __getitem__(self, ix):
        frame = self.ids[ix]
        return dict(self.dataset[frame], size_action_count=np.int32(50), size_visual_frame=np.int64(frame))


def spec(cfg, steps):
    ids = make_schedule(json.loads(Path(cfg.data.size_manifest).read_bytes()), int(cfg.actor.seed), steps)
    return ids, dict(format="direct141-v1", seed=int(cfg.actor.seed), steps=steps,
                     schedule=token(ids), teacher=recipe(cfg))


def destination(folder, group, rank):
    return folder / f"rank{rank}-pack{group:03d}.pt"


def atomic_save(path, obj):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        with tmp.open("xb") as stream:
            torch.save(obj, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp, path)  # publish complete files without replacing an existing writer
    finally:
        tmp.unlink(missing_ok=True)


def packs(blocks, rank):
    local = blocks[rank::2]
    for group, start in enumerate(range(0,len(local),PACK)):
        yield group, local[start:start+PACK]


def check_pack(path, meta, batch):
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    expected = np.concatenate([pos[pos>=0] for _,pos in batch])
    if saved["meta"] != meta or not np.array_equal(saved["index"].numpy(), expected):
        raise ValueError(f"Wrong schedule in {path.name}")
    if saved["target"].shape != (len(expected),50,14) or not torch.isfinite(saved["target"]).all():
        raise ValueError("Incomplete targets")
    return saved


@torch.no_grad()
def render(cfg, teacher, folder, steps, rank, device):
    assert rank in (0,1)
    ids, meta = spec(cfg, steps)
    blocks = grouped(ids)
    todo = []
    for group, batch in packs(blocks,rank):
        path = destination(folder, group, rank)
        if path.is_file():
            check_pack(path, meta, batch)
        else:
            todo.append((path,batch))
    if not todo:
        print("already prepared",rank,flush=True)
        return
    assert teacher.name == "global_step_50000"
    weights = resolve_policy(teacher)[1]
    assert sha(weights) == TEACHER
    cfg.actor.global_batch_size = cfg.actor.micro_batch_size = MICRO
    cfg.runner.resume_dir = None
    assert cfg.data.size_phase_clip
    net = get_model(cfg.actor.model)
    load_policy_prompts(net,weights)
    net.to(device).eval().requires_grad_(False)
    assert net.config.num_steps == 10 and not net.config.sft_image_augmentation
    wanted = [f for _,batch in todo for frames,_ in batch for f in frames]
    with patch.object(size_pools, "SequentialFrames",partial(Frames, ids=wanted)):
        loader, _ = size_pools.build_loader(cfg,1,0,sequential_frames=len(wanted))
    it = iter(loader)
    started = time.monotonic()
    for path, batch in todo:
        indices, targets, digests = [], [], {}
        for frames, positions in batch:
            data = next(it)
            keys = row_keys(data)
            assert [x[0] for x in keys] == frames
            digests.update({f:digest(k) for f,k in zip(frames,keys)})
            obs = on_device(data[0],device)
            views, masks, tok, tm, state = net._preprocess_observation(obs,train=False)
            out, pad, cache = net._build_prefix_cache(views,masks,tok,tm)
            for pos in positions:
                keep = torch.from_numpy(pos >= 0)
                z = noise(pos.clip(min=0),meta["seed"])
                result = net._sample_actions_with_prefix_cache(
                    state,out,pad,cache,noise=z.to(device).clone(),mode="eval",compute_values=False)
                indices.append(torch.from_numpy(pos)[keep])
                targets.append(result["actions"][...,:14].float().cpu()[keep])
        obj = dict(meta=meta,index=torch.cat(indices),target=torch.cat(targets),digests=digests)
        assert torch.isfinite(obj["target"]).all()
        atomic_save(path,obj)
        check_pack(path,meta,batch)
        print(path.name, len(obj["index"]), round(time.monotonic()-started,3), flush=True)


def merge(cfg, folder, steps):
    ids, meta = spec(cfg,steps)
    blocks = grouped(ids)
    target = torch.empty((len(ids),50,14),dtype=torch.float32)
    seen = torch.zeros(len(ids),dtype=torch.bool)
    digests = {}
    for rank in (0,1):
        for group, batch in packs(blocks,rank):
            saved = check_pack(destination(folder,group,rank),meta,batch)
            ix = saved["index"]
            assert not seen[ix].any()
            seen[ix] = True
            target[ix] = saved["target"]
            digests.update(saved["digests"])
    assert seen.all() and set(digests) == set(map(int,ids))
    path = folder/"teacher141.pt"
    atomic_save(path,dict(meta=meta, frames=torch.from_numpy(ids), target=target, digests=digests))
    cached = torch.load(path,map_location="cpu",mmap=True,weights_only=True)
    assert cached["meta"] == meta and torch.equal(cached["target"],target) and cached["digests"]==digests
    print("BANK141",json.dumps(dict(bytes=path.stat().st_size,sha256=sha(path),**summary(ids))), flush=True)
    return cached


def get_pair(bank, batch, rank, step):
    indices = rows(step,rank)
    keys = row_keys(batch)
    ids = [item[0] for item in keys]
    if ids != bank["frames"][indices].tolist() or any(
          digest(key) != bank["digests"][key[0]] for key in keys):
        raise ValueError("The live input does not match its scheduled teacher observation")
    if not bool((torch.as_tensor(batch[2])==50).all()):
        raise ValueError("A partial student window was supplied")
    return noise(indices.tolist(),bank["meta"]["seed"]), torch.nn.functional.pad(bank["target"][indices],(0,18))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["plan","render","merge"])
    p.add_argument("config",type=Path)
    p.add_argument("teacher",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("--steps",type=int,default=6000)
    p.add_argument("--rank",type=int,choices=[0,1])
    args = p.parse_args()
    assert __debug__
    cfg = OmegaConf.load(args.config)
    if args.mode=="plan":
        print(summary(spec(cfg,args.steps)[0]))
    elif args.mode=="render":
        assert args.rank is not None and os.environ.get("CUDA_VISIBLE_DEVICES")==str(5+args.rank)
        assert torch.cuda.device_count()==1
        args.folder.mkdir(exist_ok=True,parents=True)
        render(cfg,args.teacher,args.folder,args.steps,args.rank,torch.device("cuda:0"))
    else:
        merge(cfg,args.folder,args.steps)
