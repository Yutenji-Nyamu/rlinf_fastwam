"""Time native RGB decoding separately from a pixel-identical CPU cache lookup."""
from io import BytesIO
import hashlib
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from size_runtime import OUT


def main():
    job = OUT / "training" / "prompt-task-32"
    manifest = json.loads((job / json.loads((job/"recipe.json").read_bytes())["manifest"]).read_bytes())
    root = Path(manifest["raw"][0]["root"])
    images = ("observation.images.cam_high", "observation.images.cam_left_wrist",
              "observation.images.cam_right_wrist")
    rng = random.Random(20008)
    records = []
    for i in rng.sample(range(len(manifest["raw"])), 8):
        table = pq.read_table(root / f"data/chunk-000/episode_{i:06}.parquet", columns=list(images))
        for frame in rng.sample(range(len(table)), 12):
            for cam in images:
                value = table[cam][frame].as_py()
                payload = value["bytes"]
                if payload is None:
                    payload = (root / value["path"]).read_bytes()
                records.append(payload)

    def decode(data):
        with Image.open(BytesIO(data)) as image:
            return np.array(image.convert("RGB"))

    cache = [decode(data) for data in records]
    seen = hashlib.sha256()
    for data, pixels in zip(records, cache):
        expected = decode(data)
        if not np.array_equal(pixels, expected):
            raise ValueError("RGB mismatch")
        seen.update(memoryview(expected))
    timing = {"decode": [], "cached_copy": []}
    for repeat in range(4):
        order = list(range(len(cache)))
        rng.shuffle(order)
        modes = list(timing) if repeat%2 == 0 else list(reversed(timing))
        for mode in modes:
            start = perf_counter()
            for i in order:
                image = decode(records[i]) if mode == "decode" else cache[i].copy()
                assert image.shape == cache[i].shape
            timing[mode].append((perf_counter()-start)*1000/len(cache))
    frames = sum(int(x["spans"][0][1]) for x in manifest["raw"])
    result = dict(sample_episodes=8, triplets=len(records)//3, images=len(records),
                  pixel_sha256=seen.hexdigest(), all_identical=True,
                  formats=sorted({Image.open(BytesIO(x)).format for x in records}),
                  rgb_shape=cache[0].shape, decoded_sample_bytes=sum(x.nbytes for x in cache),
                  projected_all_camera_gib=frames*3*(sum(x.nbytes for x in cache)/len(cache))/1024**3,
                  median_ms_per_image={k:median(v) for k,v in timing.items()}, repeats_ms_per_image=timing,
                  scope="Single CPU process, encoded bytes already in RAM, before resize and augmentation")
    (OUT/"size-input-ram.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
