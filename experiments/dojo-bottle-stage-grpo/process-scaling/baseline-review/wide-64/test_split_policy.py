"""CPU check with the installed RLinf merger and a copy of the site's HF worker."""
import json
from pathlib import Path
from types import SimpleNamespace
import shutil
import sys
from tempfile import TemporaryDirectory

import torch

from split_policy import apply_to, predict_for_worker


class SamplingFixture:
    def __init__(self):
        self.calls = []

    def predict_action_batch(self, env_obs, mode):
        states = env_obs["states"]
        self.calls.append((mode, states.shape[0]))
        assert env_obs["task_descriptions"] == [str(int(i)) for i in states[:, 0]]
        assert env_obs["extra_view_images"] is None
        noise = torch.randn_like(states)
        actions = states + noise
        chains = torch.stack((states, actions), dim=1)
        timestep = torch.randint(10, (1,)).expand(len(states), 1)
        return actions, dict(prev_values=None, prev_logprobs=noise.square(),
                             model_actions=actions, forward_inputs=dict(
                                 chains=chains, denoise_inds=timestep, action=actions,
                                 images={"head": env_obs["main_images"], "wrists": env_obs["wrist_images"]}))


def run(worker_src):
    model = SamplingFixture()
    worker = SimpleNamespace(hf_model=model, cfg=SimpleNamespace(
        rollout={"dojo_train_inference_microbatch": 32}))
    ids = torch.arange(64, dtype=torch.float32).view(-1, 1)
    obs = dict(states=ids, main_images=ids+1, wrist_images=ids+2,
               extra_view_images=None, task_descriptions=[str(i) for i in range(64)])
    torch.manual_seed(129)
    expected = []
    for start in (0, 32):
        part = {k: v[start:start+32] if v is not None else None for k, v in obs.items()}
        expected.append(model.predict_action_batch(part, "train"))
    model.calls.clear()
    torch.manual_seed(129)
    actions, result = predict_for_worker(worker, obs, {"mode":"train"}, "train")
    assert model.calls == [("train",32), ("train",32)]
    assert torch.equal(actions, torch.cat([a for a, _ in expected]))

    def check(actual, halves):
        if isinstance(actual, dict):
            assert actual.keys() == halves[0].keys() == halves[1].keys()
            for key, val in actual.items():
                check(val, [h[key] for h in halves])
        elif actual is None:
            assert all(h is None for h in halves)
        else:
            assert actual.device.type == "cpu" and torch.equal(actual, torch.cat(halves))
    check(result, [r for _, r in expected])
    predict_for_worker(worker, obs, {"mode":"eval"}, "eval")
    assert model.calls[-1] == ("eval",64)
    worker.cfg.rollout.clear()
    predict_for_worker(worker, obs, {"mode":"train"}, "train")
    assert model.calls[-1] == ("train",64)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / worker_src.name
        shutil.copy2(worker_src, path)
        apply_to(path)
        first = path.read_bytes()
        apply_to(path)
        assert first == path.read_bytes()
    return dict(source_hook=True, split=[32,32], parity="all actions, old logprobs, model actions, chains, denoise indices and nested images",
                original_eval_and_baseline=True)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]))))
