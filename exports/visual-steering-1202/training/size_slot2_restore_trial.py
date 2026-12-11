"""Restore the parent AdamW settings on real two-slot windows, relaxing only after measured OOM."""
import argparse
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf, open_dict

from size_batch32_trial import launch, shard_distance


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    tmp = path.with_suffix(".next")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("slot", "parent", "checkpoint", "output", "policy"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    root = args.output
    root.mkdir(exist_ok=True)
    (root/"shared").mkdir(exist_ok=True)
    cfg = OmegaConf.load(sorted((args.slot/"launches").glob("*/size_ranking.yaml"))[-1])
    parent = OmegaConf.load(sorted((args.parent/"launches").glob("*/size_ranking.yaml"))[-1])
    layers = list(parent.actor.size_retained_layers)
    mlp = list(parent.actor.size_saved_mlp_layers)
    assert cfg.data.size_phase_clip and cfg.actor.frozen_prompt and cfg.actor.global_batch_size == 32
    assert parent.actor.micro_batch_size == 16 and parent.actor.size_shared_vision and parent.actor.size_shared_vision_key
    options = SimpleNamespace(checkpoint=args.checkpoint, output=root, steps=6, warmup=3, profile=False, prompt_length=None)
    history = read(root/"comparison.json") if (root/"comparison.json").is_file() else {}
    def run(name, micro, retained, projections, shared):
        out = root/name
        cfg.actor.size_saved_mlp_layers = projections
        cfg.actor.size_shared_vision = shared
        with open_dict(cfg.actor):
            if shared and micro == 16:
                cfg.actor.size_shared_vision_key = parent.actor.size_shared_vision_key
            else:
                cfg.actor.pop("size_shared_vision_key", None)
        if not out.is_dir():
            _, failure = launch(options, cfg, len(retained), micro, layers=retained, case_name=name)
        else:
            outcome = read(out/"outcome.json")
            if not outcome["cleanup_completed"]:
                raise RuntimeError(f"Incomplete cleanup at {out}")
            errors = [read(p) for p in out.glob("oom-rank-*.json")]
            failure = {"status":"oom", "details":errors} if errors else None
        if failure:
            history[name] = failure
        else:
            rows = [read(out/f"rank-{rank}.json") for rank in range(2)]
            if shared:
                caches = [read(out/"scratch"/f"vision-cache-rank-{rank}.json") for rank in range(2)]
                if any(not r.get("shared") or r["disabled"] for r in caches):
                    raise RuntimeError("Shared feature bank was not active")
            history[name] = dict(micro=micro, layers=retained, mlp_layers=projections, shared=shared,
                seconds=statistics.median(map(max, zip(*(r["seconds"] for r in rows)))),
                peak_reserved_gib=[r["reserved_bytes"]/2**30 for r in rows])
        save(root/"comparison.json", history)
        print(name, history[name], flush=True)
        return not failure

    def load_shards(folder):
        return [torch.load(folder/f"numerics-rank-{i}.pt", map_location="cpu", weights_only=True) for i in range(2)]

    if args.refine:
        first = read(args.policy)
        ref = root / first["reference"]
        base = load_shards(ref)
        valid = [first["name"], first["reference"]]
        for name, retained in [("six16", layers), ("three16", layers[1::2])]:
            if not run(name,16,retained,[],True):
                continue
            folder = root/name
            for rank in range(2):
                r, s = [read(p/f"rank-{rank}.json") for p in (folder, ref)]
                if any(r[k] != s[k] for k in ("initial","raw","controlled_inputs","checked_losses")):
                    raise RuntimeError(f"{name}: inputs or losses differ")
            shards = load_shards(folder)
            diffs = {k:shard_distance(base,shards,k) for k in ("gradient","delta")}
            if all(v["max_abs"] == 0 and v["ref_nonzero"] > 0 for v in diffs.values()):
                valid.append(name)
        winner = min(valid, key=lambda key: history[key]["seconds"])
        first.update(history[winner], name=winner, refined=True, compared=valid)
        save(args.policy, first)
        return

    # At B16 the two extra MLPs saved 1.34% on the parent. Release these first,
    # then thin the six full-layer saves. Keep the host feature bank enabled.
    for name, micro, retained, projections in [
        ("parent16",16,layers,mlp), ("six16",16,layers,[]),
        ("three16",16,layers[1::2],[]), ("plain16",16,[],[]), ("parent8",8,layers,mlp),
        ("six8",8,layers,[]), ("three8",8,layers[1::2],[])]:
        if not run(name,micro,retained,projections,True):
            continue
        ref = f"reference{micro}"
        # Use frozen features in the B16 reference too: a cold online vision
        # encoder consumes extra peak memory. Its cache was already validated.
        if not run(ref,micro,[],[],micro == 16):
            raise RuntimeError(f"Reference {ref} exceeded device capacity")
        out = root/name
        original = root/ref
        rows = [read(out/f"rank-{i}.json") for i in range(2)]
        for rank, row in enumerate(rows):
            other = read(original/f"rank-{rank}.json")
            for key in ("initial","raw","controlled_inputs","checked_losses"):
                if row[key] != other[key]:
                    raise RuntimeError(f"{name} {key} differs on rank {rank}")
        a, b = load_shards(original), load_shards(out)
        diffs = {k:shard_distance(a,b,k) for k in ("gradient","delta")}
        if any(r["max_abs"] != 0 or r["ref_nonzero"] == 0 for r in diffs.values()):
            raise RuntimeError(f"Two-slot numerical comparison differs: {diffs}")
        selected = dict(history[name], name=name, reference=ref, checked_steps=2, numerical_differences=diffs,
                        checkpoint=str(args.checkpoint), report=str(root/"comparison.json"))
        if micro == 16:
            if not run("old8",8,[],[],False):
                raise RuntimeError("Previously running 8 x 2 reference exceeded capacity")
            prior = root/"old8"
            for rank, row in enumerate(rows):
                old = read(prior/f"rank-{rank}.json")
                if any(row[k] != old[k] for k in ("initial","raw","controlled_inputs")):
                    raise RuntimeError("Batch layout changed the controlled inputs")
            old_shards = load_shards(prior)
            selected["previous_layout"] = dict(seconds=history["old8"]["seconds"],
                checked_loss_diffs=[abs(x-y) for x,y in zip(rows[0]["checked_losses"],read(prior/"rank-0.json")["checked_losses"])],
                gradient=shard_distance(old_shards,b,"gradient"), delta=shard_distance(old_shards,b,"delta"))
        save(args.policy, selected)
        return
    raise RuntimeError("All inherited configurations exceeded GPU capacity")


if __name__ == "__main__":
    main()
