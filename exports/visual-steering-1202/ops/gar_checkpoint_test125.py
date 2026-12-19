"""CPU round trip. Leave a NEW compact checkpoint for the isolated two-rank replay."""
from pathlib import Path
import json
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import gar_checkpoint125 as g
from gar_ae124 import compare, load


def convert(source, output):
    policy = g.read(source / "size_policy.json")
    marker = g.read(source / "size_complete.json")
    if (policy.get("gar_format") or policy["step"] != marker["step"]
            or output.name != f'global_step_{policy["step"]}'):
        raise ValueError("Expected native source and matching global_step_N destination")
    policy["gar_format"] = g.FORMAT
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    ranks = [load(source / g.SHARD.format(i)) for i in range(2)]
    for rank, state in enumerate(ranks):
        g.write_rank(output, rank, state, policy)
    g.publish(output, policy, marker["stage"], started)
    written = time.monotonic()
    print("saved", json.dumps(g.read(output / "size_complete.json")), flush=True)
    native = g.load_weights(source / g.WEIGHTS)
    weights = g.load_weights(output / g.WEIGHTS)
    compare(dict(native), dict(weights), "inference")
    for rank, state in enumerate(ranks):
        compare(state, g.load_rank(output, rank, weights), f"rank{rank}")
    print(json.dumps(dict(equal=True, keys=len(weights), ranks=len(ranks),
                          guided=policy["gar_guided"], inference_type=type(native).__name__,
                          restored_type=type(weights).__name__, metadata=hasattr(native, "_metadata"),
                          verify_s=time.monotonic() - written)), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
