"""Build four complete eight-lane groups from the recorded evaluation actions."""
import argparse
import json
from pathlib import Path

import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("recording", type=Path, help="Directory containing episodes.json, initial-match.json and queries/")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    slots = [0, 2, 9, 11]
    episodes = json.loads((args.recording/"episodes.json").read_text())
    reset = json.loads((args.recording/"initial-match.json").read_text())
    assert reset["requested_layout_ids"] == reset["actual_layout_ids"]
    assert reset["state_max_abs"] == 0.
    segments = []
    for query in range(8):
        with np.load(args.recording/"queries"/f"q{query:03d}.npz") as archive:
            actions = archive["noise4_env_actions"][:, 0]
            assert actions.shape == (12,50,14) and np.isfinite(actions).all()
            segments.append(actions[slots])
    tape = np.concatenate(segments, axis=1).repeat(8, axis=0)
    np.savez_compressed(root/"tape.npz", actions=tape, layouts=np.repeat([reset["actual_layout_ids"][i] for i in slots],8))
    receipt = {"shape": list(tape.shape), "split": "eval", "episodes": [episodes[i] for i in slots], "candidate":0}
    (root/"tape.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))

if __name__ == "__main__":
    main()
