"""Strict GAR model/rank restoration with only the original Sidney model plus an AE checkpoint.

A manifest references the exact frozen digest. Only the raw 9500 snapshot has
been verified. Refuse other mappings instead of guessing at different bases.
"""
from pathlib import Path
from time import perf_counter
import json
import sys

import torch
from gar_ae124 import load, load_rank, compare, fingerprint, originals, EXPERT

EMBED = 'paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight'
HEAD = 'paligemma_with_expert.paligemma.lm_head.weight'


def rebuild(folder, base):
    folder = Path(folder)
    meta = json.loads((folder / 'manifest.json').read_bytes())
    state = load(folder / 'ae.pt')
    keys = meta['keys']
    frozen = {k for k in keys if not k.startswith(EXPERT)}
    if len(keys) != len(set(keys)) or set(state) != set(keys) - frozen:
        raise ValueError("Incomplete or unexpected action expert")
    # In this training conversion, the shared input/output table has the LM
    # head value. Frozen parameters were promoted to FP32 after BF16 rounding.
    src = originals(Path(base), frozen)
    if set(src) != frozen or not {EMBED, HEAD} <= frozen:
        raise ValueError("Missing Sidney tensors")
    src[EMBED] = src[HEAD]
    restored = {k: v.bfloat16().float() for k, v in src.items()}
    if fingerprint(restored) != meta['frozen_sha256']:
        raise ValueError("This base or conversion does not reproduce the frozen checkpoint")
    merged = {**state, **restored}
    state.clear()
    state.update((key, merged[key]) for key in keys)
    return state


def serve(model, folder, base):
    """Opt-in alternative to size_prompts.load_policy_prompts for a built GAR model."""
    pg = model.paligemma_with_expert.paligemma
    head, embedding = pg.get_output_embeddings(), pg.get_input_embeddings()
    if head.weight is embedding.weight:
        head.weight = torch.nn.Parameter(head.weight.detach().clone(), requires_grad=False)
    model.load_state_dict(rebuild(folder, base), strict=True)
    return model


def verify(folder, original):
    base = Path(json.loads((original / "size_policy.json").read_bytes())["base_model"])
    start = perf_counter()
    state = rebuild(folder, base)
    ready = perf_counter()
    actor = original / 'actor'
    full = load(actor / 'model_state_dict/full_weights.pt')
    compare(full, state, "model")
    # Include the complete inference state and both native RLinf resume dictionaries.
    for i in range(2):
        compare(load(actor / f'local_shard_checkpoint/checkpoint_rank_{i}.pt'),
                load_rank(folder, i, state), f'rank{i}')
    snapshot = load(folder / 'ae.pt')
    files = {name: (folder/name).stat().st_size for name in
             ('manifest.json', 'ae.pt', 'rank0.pt', 'rank1.pt')}
    report = dict(full_keys=len(state), expert_keys=len(snapshot), rank_checks=2,
                  restored_equal=True, base_rebuild_s=ready-start, verify_s=perf_counter()-ready,
                  file_bytes=files, extra_frozen_bytes=0)
    with (folder / 'portable.json').open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report))


if __name__ == '__main__':
    torch.set_num_threads(1)
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
