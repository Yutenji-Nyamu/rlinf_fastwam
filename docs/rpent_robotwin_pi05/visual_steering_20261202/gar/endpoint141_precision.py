"""Exercise native FSDP input casting, then a real CPU learner projection backward."""
from pathlib import Path
import json
import sys
import torch
from torch.distributed.fsdp._runtime_utils import _cast_forward_inputs
from omegaconf import OmegaConf
from endpoint141_direct import forward, pair_bits, read_pair, PI0Pytorch
from targets140 import (get_model, load_policy_prompts, resolve_policy, choose,
                        on_device, build_loader, TEACHER, sha)


def run(template):
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.manual_seed(141)
    cfg = OmegaConf.load(template)
    assert cfg.actor.fsdp_config.cast_forward_inputs
    cfg.data.num_workers = 0
    cfg.actor.micro_batch_size = cfg.actor.global_batch_size = 2
    teacher = Path(cfg.actor.teacher140)
    bank = torch.load(cfg.actor.bank140, weights_only=True, mmap=True, map_location="cpu")
    report = dict()
    def cast(*data):
        return _cast_forward_inputs(torch.bfloat16, data=data)[1]["data"]
    z = bank["noise"].flatten(0,1)
    y = torch.nn.functional.pad(bank["target"].flatten(0,1),(0,18))
    before = cast(z,y)
    after = read_pair(*cast(*pair_bits(z,y)))
    report["rows"] = len(z)
    report["before_changed"] = [int((a != b).sum()) for a,b in zip((z,y),before)]
    report["after_changed"] = [int((a != b).sum()) for a,b in zip((z,y),after)]
    assert all(report["before_changed"]) and not any(report["after_changed"])
    assert all(torch.equal(a.view(torch.int32),b.view(torch.int32)) for a,b in zip((z,y),after))
    test = torch.zeros_like(z,requires_grad=True)
    try:
        torch.nn.functional.mse_loss(before[0]-before[1],test,reduction="none")[...,:14].mean().backward()
    except RuntimeError as exc:
        report["legacy_backward"] = str(exc)
    else:
        report["legacy_backward"] = "CPU backend accepted mixed MSE"
    torch.nn.functional.mse_loss(after[0]-after[1],test,reduction="none")[...,:14].mean().backward()
    assert torch.isfinite(test.grad).all()
    print("CAST141",json.dumps(report),flush=True)
    batch = next(iter(build_loader(cfg,1,0,sequential_frames=2)[0]))
    obs = on_device(batch[0],"cpu")
    z,y = choose(bank,batch,0)
    weights = resolve_policy(teacher)[1]
    assert sha(weights) == TEACHER
    net = get_model(cfg.actor.model)
    load_policy_prompts(net,weights)
    net.to("cpu").eval().requires_grad_(False)
    proj = net.action_out_proj.weight
    proj.requires_grad_(True)
    carried = cast(obs,*pair_bits(z,y))
    loss = forward(net,carried)
    loss.backward()
    grad = proj.grad.detach().clone()
    proj.grad = None
    baseline = PI0Pytorch.forward(net,carried[0],y,noise=z,time=torch.ones(len(z)))[...,:14].float().mean()
    baseline.backward()
    assert torch.equal(loss,baseline) and torch.equal(proj.grad,grad)
    assert torch.isfinite(grad).all() and grad.norm()>0
    report.update(real_rows=len(z),loss=float(loss.detach()),projection_grad_norm=float(grad.norm()),
                  projection_grad_numel=grad.numel(),matches_fp32=True)
    print("PRECISION141",json.dumps(report),flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
