"""Run the archived multi-task policy on the first real observation of a sorting rollout."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
for name in ("openpi", "rlinf", "rpent"):
    sys.path.insert(0, str(ROOT / "vendor" / name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-model", type=Path, required=True)
    parser.add_argument("--policy-weights", "--prompt-weights", dest="prompt_weights", type=Path, help="Optional size_prompt.pt or full_weights.pt")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    from rlinf.models.embodiment.openpi import get_model
    origin = json.loads((args.native_model / "conversion_manifest.json").read_text())
    sample = json.loads((ROOT / "example/reference.json").read_text())
    if origin["source_revision"] != sample["source_revision"]:
        raise ValueError("Reference input expects SidneyXie's pinned original revision")
    policy_cfg = OmegaConf.load(ROOT / "vendor/rlinf/examples/embodiment/config/model/pi0_5.yaml")
    policy_cfg.model_path = str(args.native_model)
    policy_cfg.num_action_chunks = 50
    policy_cfg.action_dim = 14
    policy_cfg.num_steps = 10
    policy_cfg.openpi.update(dict(config_name="pi05_sidney_robotwin", num_images_in_input=3,
                                 action_chunk=50, num_steps=10, noise_level=0.3, train_expert_only=True))
    torch.backends.cuda.enable_cudnn_sdp(False)
    device = torch.device(args.device)
    model = get_model(policy_cfg).to(device).eval()
    if args.prompt_weights is not None:
        sys.path.insert(0, str(ROOT / "inference"))
        from size_prompts import load_policy_prompts
        load_policy_prompts(model, args.prompt_weights)
    with np.load(ROOT / "example/input-0000.npz", allow_pickle=False) as data:
        inputs = {key:torch.from_numpy(data[name][None]).to(device) for key,name in
                  (("main_images","model_head"),("wrist_images","wrists"),("states","state"))}
        inputs.update(extra_view_images=None, task_descriptions=[sample["instruction"]])
        original = data["actions"].copy()
    rng = torch.Generator(device=device).manual_seed(sample["noise_seed"])
    noise = torch.randn((1,model.config.action_horizon,model.config.action_dim),
                        device=device,dtype=torch.float32,generator=rng)
    sampler = model.sample_actions
    def with_noise(observation, *args, **kwargs):
        kwargs["noise"] = noise
        return sampler(observation, *args, **kwargs)
    model.sample_actions = with_noise
    with torch.inference_mode():
        result, _ = model.predict_action_batch(inputs, mode="eval", compute_values=False)
    actions = result[0].detach().float().cpu().numpy()
    if actions.shape != (50,14) or not np.isfinite(actions).all():
        raise ValueError("Expected 50 finite 14-dimensional native actions")
    report = dict(device=args.device, shape=list(actions.shape), finite=True,
                  mean_abs_delta_to_recorded_gpu=float(np.abs(actions-original).mean()),
                  max_abs_delta_to_recorded_gpu=float(np.abs(actions-original).max()),
                  reference_noise_seed=sample["noise_seed"], model_class=model.__class__.__name__)
    if args.prompt_weights is not None:
        report["prompt_file"] = args.prompt_weights.name
        report["active_tables"] = list(getattr(model, "size_prompts", {}))
    print(json.dumps(report))
    if args.output:
        args.output.write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
