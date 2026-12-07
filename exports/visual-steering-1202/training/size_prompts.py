"""Two small tables per skill, shared by the actual OpenPI train and inference calls."""
import json
import math
from pathlib import Path
from types import MethodType

import torch
from torch import nn


def resolve_policy(model_path):
    folder = Path(model_path)
    desc = folder / "size_policy.json"
    if not desc.exists():
        return folder, None
    meta = json.loads(desc.read_text())
    weights = "actor/model_state_dict/full_weights.pt" if meta.get("kind") == "full" else "size_prompt.pt"
    return Path(meta["base_model"]), folder / weights


class PromptPair(nn.Module):
    def __init__(self, vision, action, trainable):
        super().__init__()
        self.vision = nn.Parameter(vision.detach().float().clone(), requires_grad=trainable)
        self.action = nn.Parameter(action.detach().float().clone(), requires_grad=trainable)


def _insert(emb, valid, block, tables, at, *, suffix=False):
    expanded = torch.cat(tables).to(emb).unsqueeze(0).expand(emb.shape[0], -1, -1)
    n = expanded.shape[1]
    def insert(tensor, extra):
        return torch.cat((tensor[:, :at], extra, tensor[:, at:]), dim=1)
    new_block = block.new_zeros(emb.shape[0], n)
    if suffix:
        # The original first action starts a new attention block. Put the
        # prompt and all H actions in that block, isolated from the VLM prefix.
        new_block[:, 0] = block[:, 0]
        block = block.clone()
        block[:, 0] = 0
    return (insert(emb, expanded), insert(valid, valid.new_ones(emb.shape[0], n)),
            insert(block, new_block))


def _install(model, pairs):
    if hasattr(model, "size_prompts") or not model.pi05:
        raise ValueError("Expected a fresh pi0.5 model")
    model.size_prompts = nn.ModuleDict(pairs)
    orig_prefix, orig_suffix = model.embed_prefix, model.embed_suffix

    def prefix(self, images, img_masks, lang_tokens, lang_masks):
        emb, valid, block = orig_prefix(images, img_masks, lang_tokens, lang_masks)
        return _insert(emb, valid, block, [p.vision for p in self.size_prompts.values()],
                       emb.shape[1] - lang_tokens.shape[1])

    def suffix(self, state, noisy_actions, timestep):
        emb, valid, block, cond = orig_suffix(state, noisy_actions, timestep)
        values = _insert(emb, valid, block, [p.action for p in self.size_prompts.values()],
                         0, suffix=True)
        return *values, cond
    model.embed_prefix = MethodType(prefix, model)
    model.embed_suffix = MethodType(suffix, model)


def _read(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    order = saved["order"]
    if order not in (["task"], ["guide", "task"]):
        raise ValueError(f"Invalid prompt order {order}")
    for name in order:
        v, a = saved[name]["vision"], saved[name]["action"]
        if v.ndim != 2 or a.shape != (v.shape[0], 1024) or v.shape[1] != 2048:
            raise ValueError(f"Invalid dual-end prompt width for {name}")
    return saved


def load_policy_prompts(model, path):
    if path is None:
        return model
    if Path(path).name == "full_weights.pt":
        # The serving facade first builds its original Sidney conversion and
        # normalization processors. Preserve the separately updated input
        # embeddings: some serving engines tie them to the unused LM head.
        pg = model.paligemma_with_expert.paligemma
        head, embedding = pg.get_output_embeddings(), pg.get_input_embeddings()
        if head.weight is embedding.weight:
            head.weight = nn.Parameter(head.weight.detach().clone(), requires_grad=False)
        weights = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        model.load_state_dict(weights, strict=True)
        return model
    saved = _read(path)
    device = next(model.parameters()).device
    pairs = [(key, PromptPair(**saved[key], trainable=False).to(device)) for key in saved["order"]]
    _install(model, pairs)
    return model


def train_prompt(model, length, task_prompt=None):
    from openpi.models.tokenizer import PaligemmaTokenizer

    model.requires_grad_(False)
    tokenizer = PaligemmaTokenizer()._tokenizer
    space_id = tokenizer.piece_to_id("▁")
    if space_id == tokenizer.unk_id():
        raise ValueError("No standalone whitespace piece in this tokenizer")
    device = next(model.parameters()).device
    with torch.no_grad():
        vec = model.paligemma_with_expert.embed_language_tokens(torch.tensor([space_id], device=device))
        vision = vec.float().expand(length, -1) * math.sqrt(vec.shape[-1])
        action = torch.randn(length, model.action_in_proj.out_features, device=device) * 0.02
    name = "guide" if task_prompt else "task"
    pairs = [(name, PromptPair(vision, action, trainable=True))]
    if task_prompt:
        saved = _read(task_prompt)
        if saved["order"] != ["task"]:
            raise ValueError("Guidance training needs a first-stage task prompt")
        pairs.append(("task", PromptPair(**saved["task"], trainable=False)))
    _install(model, pairs)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == length * 3072


def portable_weights(model):
    pairs = model.size_prompts
    return dict(order=list(pairs), **{
        key: {attr: getattr(pair, attr).detach().float().cpu().clone()
              for attr in ("vision", "action")} for key, pair in pairs.items()})
