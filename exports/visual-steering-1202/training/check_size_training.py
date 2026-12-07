"""CPU data/gradient acceptance on the real Sidney model, no simulator or GPU."""
import argparse
import json
import os
from collections import Counter
from pathlib import Path
from types import MethodType

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
import torch
from omegaconf import OmegaConf
from rlinf.models import get_model
from rlinf.models.embodiment.base_policy import ForwardType
from size_pools import PoolWindows, build_loader
from size_prompts import load_policy_prompts, portable_weights, resolve_policy, train_prompt
from size_worker import phase_loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--prior", type=Path)
    p.add_argument("--length", choices=[8,16,32], type=int, default=16)
    p.add_argument("--data-only", action="store_true")
    p.add_argument("--full-guide", action="store_true",
                   help="Check a fitted raw checkpoint loads exactly for the full-parameter guidance stage")
    p.add_argument("--infer-prompts", nargs="+", type=Path,
                   help="Run real CPU H50/M10 inference from each distributed prompt checkpoint")
    p.add_argument("--reviewed-subset", action="store_true",
                   help="Use one actual raw, marked-success and corrective scene before a full data build")
    args = p.parse_args()
    cfg = OmegaConf.load(args.config)
    cfg.actor.micro_batch_size = 1
    cfg.data.num_workers = 0
    pools = json.loads(Path(cfg.data.size_manifest).read_bytes())
    if args.reviewed_subset:
        from size_pools import DATA, OUTPUT, TASK, read, spans
        source = DATA / "collected-random-review-1206"
        pools = {"raw":pools["raw"][:1]}
        for key, case, start in [("marked","natural_success",0),("recovery","recovered",479)]:
            seed = 100008 if key == "marked" else 100062
            name = f"{case}-{TASK}-{seed}"
            root = OUTPUT/"marked-collected"/name if key=="marked" else source/name/"joint"
            n = read(root/"meta/info.json")["total_frames"]
            pools[key] = [dict(root=str(root),scene=f"policy-{seed}",offset=0,
                               spans=spans(root,0,n,start,key=="recovery"))]
        subset = args.output.with_suffix(".pools.json")
        subset.write_text(json.dumps(pools))
        cfg.data.size_manifest = str(subset)
        cfg.data.size_guided = True
    sampler = PoolWindows(pools, {}, cfg.actor.seed, 0, 3)
    counts = [dict(Counter(sampler.locate(i)[0] for i in range(step*32, step*32+32))) for step in range(3)]
    if len(pools) == 3:
        assert all(sum(row[k] for row in counts) == 32 for k in pools)
    loader, _ = build_loader(cfg, 1, 0)
    data = iter(loader)
    batches = [next(data) for _ in pools]
    examples = [{"pool":sampler.locate(i)[0], "images":list(b[0].images), "action_shape":list(b[1].shape),
                 "valid":b[2].tolist() if len(b) == 3 else [50]} for i,b in enumerate(batches)]
    result = dict(counts=counts,scenes={k:len(v) for k,v in pools.items()}, examples=examples)
    if args.infer_prompts:
        obs = batches[0][0]
        model = get_model(cfg.actor.model).eval()
        predictions = []
        for cp in args.infer_prompts:
            _, weights = resolve_policy(cp)
            load_policy_prompts(model, weights)
            torch.manual_seed(316)
            with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16):
                result_actions = model.sample_actions(obs, mode="eval", compute_values=False)["actions"]
                actions = model.output_transform({"actions":result_actions, "state":obs.state})["actions"]
            assert tuple(actions.shape) == (1,50,14) and torch.isfinite(actions).all()
            desc = json.loads((cp / "size_policy.json").read_bytes())
            predictions.append(dict(stage=desc["stage"], rows=desc["rows"], shape=list(actions.shape),
                                    actions0=actions[0,0].tolist()))
            # Restore the original class methods before loading a different length.
            del model.embed_prefix, model.embed_suffix, model.size_prompts
        result["predictions"] = predictions
    elif args.full_guide:
        if not cfg.data.size_guided or args.data_only:
            raise ValueError("Full guide check needs a three-pool guide config")
        model = get_model(cfg.actor.model)
        cp = Path(cfg.actor.model.model_path) / "actor/model_state_dict/full_weights.pt"
        saved = torch.load(cp, map_location="cpu", mmap=True, weights_only=True)
        current = model.state_dict()
        assert current.keys() == saved.keys()
        assert all(torch.equal(saved[k], current[k]) for k in saved)
        with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
            loss = phase_loss(model, batches[-1])
        assert torch.isfinite(loss)
        result.update(full_tensors_exact=len(saved), loss=float(loss),
                      raw_checkpoint=str(cp.parent.parent.parent))
    elif not args.data_only:
        model = get_model(cfg.actor.model)
        torch.manual_seed(316)
        train_prompt(model,args.length,args.prior)
        if cfg.data.size_guided:
            model.sft_forward = MethodType(phase_loss,model)
        pair = model.size_prompts["guide" if args.prior else "task"]
        trainable = {k:p for k,p in model.named_parameters() if p.requires_grad}
        assert len(trainable) == 2
        before = {k:p.detach().clone() for k,p in trainable.items()}
        with torch.autocast("cpu",torch.bfloat16):
            loss = model(forward_type=ForwardType.SFT, data=batches[-1])
        loss.backward()
        grads = {k:float(p.grad.norm()) for k,p in trainable.items()}
        assert all(v>0 and v<float("inf") for v in grads.values())
        opt = torch.optim.AdamW(trainable.values(),lr=0.2)
        opt.step()
        result.update(loss=float(loss.detach()), gradients=grads, changed={
            k:float((p.detach()-before[k]).abs().max()) for k,p in trainable.items()
        }, trainable=sum(p.numel() for p in trainable.values()), order=list(model.size_prompts))
        portable = portable_weights(model)
        if args.prior:
            prior = torch.load(args.prior, map_location="cpu", weights_only=True)
            assert all(torch.equal(prior["task"][key], portable["task"][key]) for key in ("vision","action"))
            result["old_task_bit_identical"] = True
        torch.save(portable,args.output.with_suffix(".pt"))
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
