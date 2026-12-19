"""CPU tests of GAR requests, real Sidney H50/M10 decoding and mixed fixed-width batches."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import io
import json
import os
import sys

import numpy as np

import gar_policy119 as p
import cabinet_policy73

sys.path.insert(0, str(p.GAR))
os.environ["TORCH_COMPILE_DISABLE"] = os.environ["TORCHDYNAMO_DISABLE"] = "1"


def get_request(k):
    demo = json.loads((p.GAR / "cases118.json").read_bytes())["episode_zero"]
    window = next(r for r in demo["examples"] if r["window"] == [101, 150])
    goals = [dict(**r, values=demo["controls"][r["role"]]["command"],
                  offset=13 if "grab_" in r["role"] else 7) for r in window["priority"][:k]]
    return dict(task="put_object_cabinet", seed=0, call=1, noise_seed=119,
                gar=dict(phase="open", goals=goals, available=4, budget=k))


def batch(model, predict, requests, normalizer):
    """Same request and audit objects as the service, without RPC or CUDA."""
    from batched_pi05 import REQUEST_KEY
    service = SimpleNamespace(model=model, original_sampler=model.sample_actions)
    rows = [{REQUEST_KEY: r} for r in requests]
    expected = json.loads(json.dumps(requests))

    def process(items):
        commands, _ = model.predict_action_batch()
        results = []
        for row, command in zip(items, commands, strict=True):
            assert row[REQUEST_KEY]["gar_audit"]["steps"] == 10
            results.append(dict(request=row[REQUEST_KEY], action=command))
        return results

    def call(*args, **kwargs):
        return service.original_sampler(*args, **kwargs)

    with patch.object(model, "sample_actions", call), patch.object(model, "predict_action_batch", predict, create=True):
        out = p.run_fixed(service, rows, process, normalizer)
    assert [r["request"] for r in out] == expected
    assert requests == expected
    return out


def real():
    import pyarrow.parquet as pq
    from PIL import Image
    import torch
    from omegaconf import OmegaConf
    from openpi import transforms
    from openpi.shared import normalize
    from rlinf.models.embodiment.openpi import get_model
    import bridge116

    src = p.B / "size-ranking-1207/cabinet-priority/regrasp-v1/clean-pools.json"
    root = Path(json.loads(src.read_bytes())["raw"][0]["root"])
    table = pq.read_table(root / "data/chunk-000/episode_000000.parquet", use_threads=False)

    def photo(camera):
        row = table["observation.images.cam_" + camera][100].as_py()
        with Image.open(io.BytesIO(row["bytes"]) if row.get("bytes") else root / row["path"]) as img:
            return torch.from_numpy(np.array(img.convert("RGB")))

    tasks = {row["task_index"]: row["task"] for row in
             map(json.loads, (root / "meta/tasks.jsonl").read_bytes().splitlines())}
    inputs = dict(main_images=photo("high")[None],
                  wrist_images=torch.stack([photo("left_wrist"), photo("right_wrist")])[None],
                  states=torch.tensor(table["observation.state"][100].as_py(), dtype=torch.float32)[None],
                  task_descriptions=[tasks[table["task_index"][100].as_py()]], extra_view_images=None)
    cfg = OmegaConf.load(p.B / "training/config/sidney_sft_base.yaml").actor.model
    normalizer = transforms.Normalize(normalize.load(Path(cfg.openpi_data.norm_stats_path).parent),
                                      use_quantiles=False)
    net = get_model(cfg).to("cpu").eval()
    noise = torch.randn((1, 50, 32), generator=torch.Generator().manual_seed(119))
    original_sample = net.sample_actions
    net.sample_actions = lambda *args, **kw: original_sample(*args, noise=noise.clone(), **kw)
    original_predict = net.predict_action_batch

    def predict():
        return original_predict(inputs, mode="eval", compute_values=False)

    with torch.inference_mode(), patch.object(cabinet_policy73, "WIDTH", 1):
        ref = predict()[0][0]
        bridge116.install(net)
        os.environ["GAR_BUDGET"] = "0"
        free = batch(net, predict, [get_request(0)], normalizer)[0]
        assert torch.equal(ref, free["action"])
        os.environ["GAR_BUDGET"] = "2"
        guided = batch(net, predict, [get_request(2)], normalizer)[0]
        assert guided["gar_audit"]["cells"] == 7
        assert torch.isfinite(guided["action"]).all()
        print(json.dumps(dict(base=Path(cfg.model_path).name, zero_equal=True,
                              budget_two=guided["gar_audit"], width=1)))


def fixed():
    """Run the RPC worker and JSONL logger locally, replacing CUDA and the base weights."""
    from contextlib import ExitStack
    import tempfile
    import torch
    import bridge116
    from omegaconf import OmegaConf
    from openpi import transforms
    from openpi.shared import normalize
    import batched_pi05 as batched
    from test_bridge116 import tiny

    cfg = OmegaConf.load(p.B / "training/config/sidney_sft_base.yaml").actor.model
    stats = normalize.load(Path(cfg.openpi_data.norm_stats_path).parent)
    undo = transforms.Unnormalize(stats, use_quantiles=False)
    widths = []

    def init(service, *_):
        net = service.model = tiny().eval()
        sample = net.sample_actions

        def sample_cpu(obs, noise):
            return {"actions": sample("cpu", obs, noise=noise, num_steps=10)}

        def predict(inputs, **kwargs):
            n = len(inputs["states"])
            widths.append(n)
            obs = SimpleNamespace(images=[torch.zeros(n, 3, 14, 14) for _ in range(3)],
                                  masks=[torch.ones(n, dtype=torch.bool) for _ in range(3)],
                                  tokens=torch.ones(n, 2, dtype=torch.long),
                                  token_masks=torch.ones(n, 2, dtype=torch.bool),
                                  state=torch.zeros(n, 32))
            out = net.sample_actions(obs)["actions"][..., :14]
            return torch.as_tensor(undo({"actions": out.numpy(), "state": obs.state[:, :14].numpy()})["actions"]), {}

        net.predict_action_batch = predict
        net.sample_actions = sample_cpu

    def cpu(fn):
        def wrapped(*args, **kwargs):
            if kwargs.get("device") == "cuda:0":
                kwargs["device"] = "cpu"
            return fn(*args, **kwargs)
        return wrapped

    def main():
        svc = batched.BatchedPi05(checkpoint, p.B / "rlinf", 0, 16, 15, log)
        try:
            reqs = [get_request(4) for _ in range(5)]
            rows = []
            for i, request in enumerate(reqs):
                plan = request["gar"]
                plan.update(available=i, goals=plan["goals"][:i])
                rows.append(dict(main_images=None, wrist_images=None, extra_view_images=None,
                                 states=np.zeros((1, 14), np.float32),
                                 task_descriptions=["open drawer"], _collection_request=request))
            with ExitStack() as stack:
                stack.enter_context(patch.object(torch.cuda, "set_device"))
                stack.enter_context(patch.object(torch.cuda, "max_memory_allocated", return_value=0))
                for key in ["Generator", "randn", "as_tensor"]:
                    stack.enter_context(patch.object(torch, key, cpu(getattr(torch, key))))
                answers = svc._predict_group(rows)
            metrics = json.loads(log.read_bytes())["requests"]
            assert widths == [16]
            assert [a["request"] for a in answers] == reqs
            assert [a["gar_audit"]["cells"] for a in answers] == [0, 6, 7, 13, 14]
            for a, m in zip(answers, metrics, strict=True):
                assert m["numerical_width"] == 16 and m["gar_audit"] == a["gar_audit"]
                assert m["gar"] == a["request"]["gar"] and a["gar_audit"]["steps"] == 10
            print(json.dumps(dict(width=widths[0], audits=[a["gar_audit"] for a in answers])))
        finally:
            svc.batches.close()

    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory)
        log = checkpoint / "metrics.jsonl"
        model = tiny()
        bridge116.install(model)
        torch.nn.init.normal_(model.gar_mask_proj.weight, std=0.01)
        weights = checkpoint / "actor/model_state_dict/full_weights.pt"
        weights.parent.mkdir(parents=True)
        torch.save(model.state_dict(), weights)
        (checkpoint / "size_policy.json").write_text(json.dumps(dict(
            kind="full", update_scope="action_expert", base_model=cfg.model_path, gar_guided=True)))
        os.environ["GAR_BUDGET"] = "4"
        with (patch.object(batched, "main", main), patch.object(batched, "BatchedPi05", batched.BatchedPi05),
              patch.object(batched.Pi05VLAFacade, "__init__", init)):
            p.serve()
        for invalid in ([dict(slot=0, role="pick", offset=0, values=[0.] * 6)],
                        [dict(slot=1, role="close_end", offset=6, values=[0.])] * 2):
            request = get_request(4)
            request["gar"].update(available=len(invalid), goals=invalid)
            try:
                p.unpack([request])
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid goals accepted")


if __name__ == "__main__":
    import torch
    assert not torch.cuda.is_available()
    torch.set_num_threads(4)
    if sys.argv[1:] == ["--real"]:
        real()
    elif not sys.argv[1:]:
        fixed()
    else:
        raise SystemExit("gar_policy_test119.py [--real]")
