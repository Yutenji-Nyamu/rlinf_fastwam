"""Reduced-width CPU check using the installed OpenPI joint path, not a GPU speed test."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import json
import torch
from gar_cache124 import cached_forward, gemma
from openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel


def gemma_tower(width, action):
    config = gemma.GemmaConfig(head_dim=16, hidden_size=width, intermediate_size=width*2,
                               num_attention_heads=8, num_hidden_layers=3, num_key_value_heads=1,
                               vocab_size=32, hidden_activation="gelu_pytorch_tanh",
                               use_adarms=action, adarms_cond_dim=width if action else None)
    return gemma.GemmaModel(config).train().bfloat16()


def check():
    torch.manual_seed(16)
    torch.set_num_threads(2)
    prefix = gemma_tower(128, False).requires_grad_(False)
    action = gemma_tower(64, True)
    pg = NS(language_model=prefix, model=NS(language_model=prefix), config=NS(text_config=prefix.config))
    tower = NS(paligemma=pg, gemma_expert=NS(model=action), training=True)
    kv = {}
    original = gemma.eager_attention_forward
    def record(module, q, k, v, mask, scale):
        idx = next(i for i, layer in enumerate(prefix.layers) if module is layer.self_attn)
        kv.setdefault(idx, torch.stack([k[:, :, :968], v[:, :, :968]], dim=1).detach().clone())
        return original(module, q, k, v, mask, scale)
    x = torch.randn(1, 968, 128, dtype=torch.bfloat16)
    valid = torch.arange(1018)[None, :] < 850
    valid[:, 968:] = True
    visible = valid[:, None, :] & valid[:, :, None]
    visible[:, :968, 968:] = False
    mask = torch.where(visible[:, None], 0., -2.3819763e38)
    position = valid.long().cumsum(-1)-1
    samples = []
    for i in range(2):
        y = torch.randn(1, 50, 64, dtype=torch.bfloat16, requires_grad=True)
        cond = torch.randn(1, 64, dtype=torch.bfloat16)
        samples.append(dict(position_ids=position, inputs_embeds=[x, y], adarms_cond=[None, cond],
                            past_key_values=None, attention_mask=mask, use_cache=False))

    def run(fn, args):
        action.zero_grad(set_to_none=True)
        y = args['inputs_embeds'][1]
        y.grad = None
        out = fn(**args)[0][1]
        out.float().square().mean().backward()
        return [out.detach().clone(), y.grad.detach().clone()] + [
            p.grad.detach().clone() for p in action.parameters() if p.grad is not None]

    def reference(sample):
        kv.clear()
        with patch.object(gemma, "eager_attention_forward", new=record):
            output = run(lambda **kw: PaliGemmaWithExpertModel.forward(tower, **kw), sample)
        return torch.stack([kv[i] for i in range(3)], dim=1), output
    cold, _ = reference(samples[0])
    fresh, ref = reference(samples[1])
    diff = (cold != fresh).any(-1)
    bench = dict(valid_changed=int(diff[..., :850].sum()), padding_changed=int(diff[..., 850:].sum()))
    for full in (True, False):
        got = run(lambda **kw: cached_forward(tower, cold, [2], full, **kw), samples[1])
        eq = [torch.equal(a, b) for a, b in zip(got, ref, strict=True)]
        bench["full" if full else "short"] = dict(output=eq[0], input_grad=eq[1],
              gradients=len(eq)-2, equal_gradients=sum(eq[2:]), max_abs=max(
                  float((a.float()-b.float()).abs().max()) for a, b in zip(got,ref,strict=True)))
    return bench


if __name__ == '__main__':
    print(json.dumps(check()))
