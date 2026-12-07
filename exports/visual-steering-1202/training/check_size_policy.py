"""Load a size checkpoint through the deployed service and predict from one actual episode."""
import argparse
import io
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--card", type=int, choices=[5, 6], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ops"))
    from size_runtime import environment, setting

    if os.environ.get("SIZE_CHECK_SERVING_ENV") != "1":
        env = dict(environment(args.card), SIZE_CHECK_SERVING_ENV="1")
        python = setting("--pi05-python")
        os.execve(python, [python, "-uB", *sys.argv], env)
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image
    from size_policy_service import SizePolicy
    from size_pools import raw_root

    root = raw_root()
    table = pq.read_table(root / "data/chunk-000/episode_000000.parquet")
    first = table.slice(0, 1).to_pylist()[0]
    tasks = {row["task_index"]: row["task"] for row in
             map(json.loads, (root / "meta/tasks.jsonl").read_text().splitlines())}
    def camera(key):
        item = first["observation.images." + key]
        source = io.BytesIO(item["bytes"]) if item["bytes"] is not None else root / item["path"]
        with Image.open(source) as image:
            return np.asarray(image.convert("RGB"))
    observation = dict(main_images=camera("cam_high")[None],
                       wrist_images=np.stack([camera("cam_left_wrist"), camera("cam_right_wrist")])[None],
                       extra_view_images=None, states=np.asarray(first["observation.state"], np.float32)[None],
                       task_descriptions=[tasks[first["task_index"]]], _collection_request={"noise_seed": 316})
    policy = SizePolicy(args.checkpoint, Path(setting("--pi05-rlinf-repo")), 316, 1, 0,
                        args.output.with_suffix(".batches.jsonl"))
    try:
        actions = policy.predict(observation)["action"]
        if actions.shape != (50, 14) or not np.isfinite(actions).all():
            raise ValueError("Expected a finite H50 x 14 action")
        desc = json.loads((args.checkpoint / "size_policy.json").read_text())
        result = dict(model=desc, checkpoint=str(args.checkpoint), card=args.card,
                      input="official scene 0 frame 0, raw 3 cameras, native state14",
                      shape=list(actions.shape), action0=actions[0].tolist(),
                      max_abs=float(np.abs(actions).max()), steps=len(actions))
        args.output.write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
    finally:
        policy.close()


if __name__ == "__main__":
    main()
