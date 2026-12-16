"""Five saved handovers, one physical starting point per scene. Compare H50 before full episodes."""
from pathlib import Path
import json
import sys
import numpy as np
from size_runtime import EVALUATION, setting
from cabinet_policy73 import policy, WIDTH


def read(p):
    return json.loads(p.read_bytes())


def probe(root):
    from size_policy_service import batched_pi05
    rows = read(root / "request.json")["rows"]
    tables = {}
    for row in rows:
        if row["name"].startswith("recenter-"):
            spec = read(Path(row["weight"]) / "size_slots.json")
            tables[row["name"]] = spec["tables"]["recenter"]
    tables["task"] = spec["tables"]["task"]
    path = root / "probe"
    path.mkdir(exist_ok=True)
    (path / "size_slots.json").write_text(json.dumps(dict(base_model=spec["base_model"], tables=tables)))
    service = policy(False)(path, Path(setting("--pi05-rlinf-repo")), 0, WIDTH, 0, root / "probe.jsonl")
    try:
        queries, output = {}, {}
        for uid, record in read(root / "pair.json").items():
            tick = record["recenter-best"]["rec"]
            if tick is None:
                continue
            folder = EVALUATION / "cabinet-recenter-best-cabinet-train-origin192-v1/formal/A" / ("seed-" + uid)
            chunks = map(json.loads, (folder / "chunks.jsonl").read_bytes().splitlines())
            call, event = next((j, c) for j, c in enumerate(chunks, 1) if c["start"] == tick)
            assert event["route"] == ["recenter", "task"]
            with np.load(folder / f"input-{tick:04}.npz") as obs:
                pack = dict(main_images=obs["model_head"][None], wrist_images=obs["wrists"][None],
                            extra_view_images=None, states=obs["state"][None], task_descriptions=[event["instruction"]])
            queries[uid] = (pack, dict(seed=int(uid), call=call, noise_seed=event["noise_seed"]))
            output[uid] = {}
        assert len(queries) == 5

        def act(label, order):
            route = ["task"] if label == "task" else [label, "task"]
            batch = [{**queries[u][0], batched_pi05.REQUEST_KEY: dict(queries[u][1], prompt_route=route)} for u in order]
            return [value["action"] for value in service._predict_group(batch)]

        seeds = list(queries)
        for label in tables:
            actions = act(label, seeds)
            for u, a in zip(seeds, actions, strict=True):
                output[u][label] = a
        errors = {}
        for label in ("task", "recenter-44500"):
            for n in (1, 7, WIDTH):
                order = (seeds[::-1] * WIDTH)[:n]
                values = act(label, order)
                errors[f"{label}-{n}"] = max(float(np.abs(a - output[u][label]).max())
                                              for u, a in zip(order, values, strict=True))
        for u, values in output.items():
            np.savez(root / f"candidate-{u}.npz", **values)
        (root / "width-check.json").write_text(json.dumps(errors))
        print(errors, flush=True)
    finally:
        service.batches.close()


if __name__ == "__main__":
    probe(Path(sys.argv[1]))
