"""CPU comparison of the raw N10 endpoint, native N1 sampler and SFT objective."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import torch
from omegaconf import OmegaConf
from endpoint141_direct import FullWindows, forward, sample_pair, pair_bits
from targets140 import generate, on_device
from dist140 import predict_once


def test(cfg, teacher):
    if torch.cuda.is_available():
        raise RuntimeError("CPU only")
    torch.set_num_threads(2)
    torch.manual_seed(141)
    report = {}
    pools = json.loads(Path(cfg.data.size_manifest).read_bytes())
    def make(start):
        return FullWindows(pools, {}, cfg.actor.seed, start, 6000, 32)
    ds = make(0)
    stats = set()
    for i in range(len(ds)):
        _, row, frame, length = ds.locate(i)
        assert length == 50 and 0 <= frame and frame + 50 <= row["spans"][0][1]
        stats.add(row["offset"] + frame)
    report.update(draws=len(ds), unique_windows=len(stats))
    d = make(500)
    assert all(d.locate(i) == ds.locate(i + 500 * 32) for i in range(32 * 500))
    report["resume_verified_draws"] = 32 * 500
    with TemporaryDirectory() as tmp:
        net, batch, bank = generate(cfg, teacher, Path(tmp) / "two.pt", torch.device("cpu"), 4, True)
        # First two starts are complete. SequentialFrames has artificial lengths.
        obs = on_device(batch[0], "cpu")
        batch = (obs, batch[1], torch.full((2,), 50), batch[-1])
        z, y = sample_pair(bank, batch, int(cfg.actor.seed), 1, 500)
        assert all(torch.equal(x, v) for x,v in zip((z, y), sample_pair(
                   bank, batch, int(cfg.actor.seed), 1, 500)))
        with torch.no_grad():
            views, masks, tok, tm, state = net._preprocess_observation(obs, train=False)
            _, pad, kv = net._build_prefix_cache(views, masks, tok, tm)
            native = predict_once(net, state, pad, kv, z)
            ref = (native[..., :14] - y[..., :14]).float().square().mean()
            wrong = (native[..., :14] - y.flip(0)[..., :14]).float().square().mean()
            report.update(native_direct=float(ref), wrong_row=float(wrong))
            std = bank["target"].std(dim=0, unbiased=False)
            report["teacher_noise_std_rms"] = float(std.square().mean().sqrt())
            predictions = torch.stack([predict_once(net, state, pad, kv, z0)[..., :14]
                                       for z0 in bank["noise"]])
            paired = (predictions-bank["target"]).square().mean()
            unpaired = (predictions-bank["target"].roll(1,0)).square().mean()
            report.update(paired=float(paired), wrong_noise=float(unpaired))
        net.action_out_proj.weight.requires_grad_(True)
        sft = forward(net,(obs,*pair_bits(z,y)))
        sft.backward()
        g = net.action_out_proj.weight.grad
        report.update(sft=float(sft.detach()), abs_delta=float(abs(sft.detach()-ref)),
                      grad_norm=float(g.norm()))
        assert torch.isfinite(g).all() and g.norm()>0
        # Verify the algebra under identical forward features, independently of
        # possible eval-vs-joint attention-kernel roundoff.
        out = []
        with torch.no_grad():
            handle = net.action_out_proj.register_forward_hook(
                lambda module, inputs, output: out.append(output.detach().clone()))
            try:
                loss = forward(net,(obs,*pair_bits(z,y)))
            finally:
                handle.remove()
            delta = ((z-out[-1]-y)[...,:14].square().mean()-loss).abs()
            report["same_forward_delta"] = float(delta)
            assert delta < 1e-7
    print("ENDPOINT141",json.dumps(report),flush=True)


if __name__ == "__main__":
    test(OmegaConf.load(sys.argv[1]), Path(sys.argv[2]))
