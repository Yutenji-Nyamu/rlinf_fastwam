"""Dojo GRPO rollout: one 64-lane query, two consecutive native 32-lane forwards."""
from pathlib import Path


def predict_split32(model, env_obs, **kwargs):
    """Keep the first result on CPU while sampling the second group of 32."""
    import torch
    from rlinf.utils.nested_dict_process import cat_list_of_dict_tensor, put_tensor_device

    outputs = []
    if len(env_obs["states"]) != 64:
        raise ValueError("Expected 64 lanes for two 32-lane model calls")
    for start in (0, 32):
        # EnvOutput.prepare_observations: batched camera/state tensors and
        # task-description lists, with missing camera views represented by None.
        part = {k: v[start:start+32] if v is not None else None for k, v in env_obs.items()}
        with torch.no_grad():
            actions, result = model.predict_action_batch(env_obs=part, **kwargs)
        outputs.append(put_tensor_device({"actions": actions, "result": result}, "cpu"))
        del actions, result
    batch = cat_list_of_dict_tensor(outputs)
    # The framework's concatenate skips None; keep optional model fields such
    # as prev_values present for callers that use result["prev_values"].
    for key, value in outputs[0]["result"].items():
        if value is None:
            batch["result"][key] = None
    if not getattr(model, "_dojo_split32_reported", False):
        logprobs = batch["result"]["prev_logprobs"]
        chains = batch["result"]["forward_inputs"]["chains"]
        print(f"[Dojo rollout] 64=32+32 actions={tuple(batch['actions'].shape)} "
              f"old_logprobs={tuple(logprobs.shape)} chains={tuple(chains.shape)} "
              f"device={chains.device}", flush=True)
        model._dojo_split32_reported = True
    return batch["actions"], batch["result"]


def predict_for_worker(worker, env_obs, kwargs, mode):
    if (mode == "train" and worker.cfg.rollout.get("dojo_train_inference_microbatch") == 32
            and len(env_obs["states"]) == 64):
        return predict_split32(worker.hf_model, env_obs, **kwargs)
    return worker.hf_model.predict_action_batch(env_obs=env_obs, **kwargs)


def apply_to(worker_path):
    """Install into only the experiment's private RLinf source before worker startup."""
    worker = Path(worker_path)
    hook = "from .dojo_split_policy import predict_for_worker"
    before = '''actions, result = self.hf_model.predict_action_batch(
                    env_obs=env_obs,
                    **kwargs,
                )'''
    after = hook + "\n                actions, result = predict_for_worker(self, env_obs, kwargs, mode)"
    text = worker.read_text(encoding="utf-8")
    if hook not in text:
        if text.count(before) != 1:
            raise RuntimeError(f"Expected the native HF worker's single sampling call in {worker.name}")
        text = text.replace(before, after, 1)
    compile(text, str(worker), "exec")
    helper = worker.with_name("dojo_split_policy.py")
    tmp = helper.with_suffix(".tmp")
    tmp.write_bytes(Path(__file__).read_bytes())
    tmp.replace(helper)
    if text != worker.read_text(encoding="utf-8"):
        tmp = worker.with_suffix(".split-tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(worker)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    apply_to(parser.parse_args().worker)
