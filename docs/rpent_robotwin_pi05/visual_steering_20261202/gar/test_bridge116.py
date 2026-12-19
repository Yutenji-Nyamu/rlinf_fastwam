"""CPU wiring test with real OpenPI classes, random tiny weights and synthetic image/token inputs."""
import os
os.environ['TORCH_COMPILE_DISABLE']='1'
os.environ['TORCHDYNAMO_DISABLE']='1'
import json,sys,torch
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
from openpi.models_pytorch import pi0_pytorch as m, gemma_pytorch
from openpi import transforms
from openpi.shared import normalize
torch.set_num_threads(2)
import numpy as np
import bridge116 as gar
import conditioning115
from label114 import draw_mask, identify, raw
from guide_data111 import windows

def tiny():
    cfg=SimpleNamespace(pi05=True,paligemma_variant='dummy',action_expert_variant='dummy',action_dim=32,action_horizon=50,dtype='float32')
    init=gemma_pytorch.PaliGemmaForConditionalGeneration
    def reduced(config):
        config.text_config.vocab_size=64
        config.vision_config.hidden_size=64
        config.vision_config.num_hidden_layers=1
        config.vision_config.intermediate_size=128
        config.vision_config.num_attention_heads=4
        config.vision_config.image_size=14
        config.vision_config.projection_dim=64
        return init(config=config)
    with patch.object(gemma_pytorch,'PaliGemmaForConditionalGeneration',reduced):
        model=m.PI0Pytorch(cfg)
    model._preprocess_observation=lambda obs,train: (obs.images,obs.masks,obs.tokens,obs.token_masks,obs.state)
    return model
def observation():
    return SimpleNamespace(images=[torch.rand(2,3,14,14) for _ in range(3)],masks=[torch.ones(2,dtype=torch.bool) for _ in range(3)],tokens=torch.tensor([[2,3],[10,12]]),token_masks=torch.ones(2,2,dtype=torch.bool),state=torch.zeros(2,32))

def check(path, stats_file):
    torch.manual_seed(116)
    actions, state = next(raw(path))
    _, y, valid = windows(state, actions)
    events = identify(np.vstack([state[0], actions]))
    starts = np.array([events["align"][1] - 20, len(actions) - 24])
    known = torch.from_numpy(draw_mask(events, starts, 4))
    valid = torch.from_numpy(valid[starts])
    assert not (known & ~valid[..., None]).any() and known.any() and not valid.all()
    if stats_file.name != "norm_stats.json":
        raise ValueError("Pass the Sidney RoboTwin norm_stats.json")
    stats = normalize.load(stats_file.parent)
    assert "actions" in stats and "state" in stats
    normalized = transforms.Normalize(stats, use_quantiles=False)({"actions": y[starts], "state": state[starts]})
    batch = transforms.PadStatesAndActions(32)(normalized)
    originals = y[starts]
    expected = (originals - stats["actions"].mean[:14]) / (stats["actions"].std[:14] + 1e-6)
    np.testing.assert_allclose(batch["actions"][..., :14], expected)
    a = torch.as_tensor(batch["actions"], dtype=torch.float32)
    assert not a[..., 14:].count_nonzero()
    noise = torch.randn_like(a)
    t = torch.tensor([0.27, 0.91])
    model = tiny().eval()
    obs = observation()
    obs.state = torch.as_tensor(batch["state"], dtype=torch.float32)
    blank = torch.zeros_like(known)
    with torch.no_grad():
        ref = model.sample_actions("cpu", obs, noise=noise, num_steps=5)
        err = model(obs, a, noise=noise, time=t)
        base = (err[..., :14].masked_fill(~valid[..., None], 0).sum((1, 2)) / (14 * valid.sum(1))).mean()
        gar.install(model)
        pred = gar.sample(model, obs, a, blank, noise=noise, steps=5)
        assert torch.equal(ref, pred)
        assert torch.equal(base, gar.loss(model, obs, a, blank, valid, noise, t))
    seen = []
    outputs = []
    hi = model.action_in_proj.register_forward_pre_hook(lambda m, args: seen.append(args[0].detach().clone()))
    ho = model.action_out_proj.register_forward_hook(lambda m, args, out: outputs.append(out))
    model.train()
    model.gradient_checkpointing_enabled = True
    loss = gar.loss(model, obs, a, known, valid, noise, t)
    x, target, use = conditioning115.training_input(a, noise, t, known, valid)
    assert torch.equal(x, seen[0])
    assert torch.equal(loss, conditioning115.loss(outputs[0], target, use))
    outputs[0].retain_grad()
    loss.backward()
    g = outputs[0].grad
    ho.remove()
    assert not g[..., 14:].count_nonzero() and not g[..., :14][~use].count_nonzero()
    assert g[..., :14][use].abs().sum() > 0
    grad = model.gar_mask_proj.weight.grad.norm().item()
    assert grad > 0 and np.isfinite(grad)
    assert all(p.grad is None and not p.requires_grad for p in model.paligemma_with_expert.paligemma.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.paligemma_with_expert.gemma_expert.parameters())
    with torch.no_grad():
        model.gar_mask_proj.weight.add_(model.gar_mask_proj.weight.grad, alpha=-0.1)
    model.eval()
    seen.clear()
    goals = a[..., :14].masked_fill(~known, float("nan"))
    sampled = gar.sample(model, obs, goals, known, noise=noise, steps=5)
    hi.remove()
    assert len(seen) == 5 and all(torch.equal(each[..., :14][known], a[..., :14][known]) for each in [*seen, sampled])
    assert sampled.isfinite().all()
    repeated = gar.sample(model, obs, a, known, noise=noise, steps=5)
    assert torch.equal(sampled, repeated)
    decoded = transforms.Unnormalize(stats, use_quantiles=False)({
        "actions": sampled.numpy(), "state": batch["state"]
    })
    delta = np.abs(decoded["actions"][..., :14] - originals)[known.numpy()].max()
    assert delta < 1e-6
    assert torch.equal(ref, gar.sample(model, obs, goals, blank, noise=noise, steps=5))
    assert torch.equal(ref, model.sample_actions("cpu", obs, noise=noise, num_steps=5))
    return dict(backend="CPU, installed OpenPI PI0Pytorch, synthetic vision and language, random dummy Gemma width 64",
                normalization="Sidney RoboTwin mean/std", episode=0, zero_based_starts=starts.tolist(),
                known_cells=int(known.sum()), supervised_cells=int(use.sum()), padded_cells=int((~valid).sum() * 14),
                steps_checked=len(seen), known_violations=0, masked_gradient_violations=0,
                max_raw_target_error=float(delta), unknown_goal_placeholders_ignored=True,
                marker_grad_norm=grad, frozen_paligemma=True, action_expert_nonzero_grad=True,
                zero_guide_sample_max_abs_delta=float((pred - ref).abs().max()), masked_loss_matches_reference=True)


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]), Path(sys.argv[2]))))
