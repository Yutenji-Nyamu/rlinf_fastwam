"""Package an existing policy prefix up to the verified teacher takeover."""
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np


def load_prefix(origin, attempt, stop, teacher_steps):
    origin = Path(origin)
    native = json.loads((attempt / "native-success.json").read_bytes())
    replay = json.loads((attempt / "replay.json").read_bytes())
    executed = native.get("executed_actions", native["spans"][-1][1])
    if (native["native_success"] is not True or executed != teacher_steps
            or native["prefix"] != stop or replay["prefix"] != stop
            or Path(replay["source"]).resolve() != origin.resolve()):
        raise ValueError("The policy prefix and the accepted teacher run differ")
    initial = json.loads((origin / "initial.json").read_bytes())
    with np.load(origin / "scorer.npz", allow_pickle=False) as data:
        trace = data["step_xyz_tcp_grip_qpos"][:stop]
    if trace.shape != (stop, 32) or not np.array_equal(trace[:, 0], np.arange(1, stop+1)):
        raise ValueError("Missing original action-aligned scorer rows")
    states = np.vstack([initial["initial_qpos"], trace[:, 18:32]])[:stop]
    chunks, actions = [], []
    covered = 0
    for chunk in map(json.loads, (origin / "chunks.jsonl").read_bytes().splitlines()):
        start = chunk["start"]
        if start >= stop:
            break
        end = min(stop, chunk["end"])
        if start != covered or not start < end <= start+50:
            raise ValueError("Non-contiguous policy prefix")
        with np.load(origin / f"input-{start:04d}.npz", allow_pickle=False) as data:
            if not np.array_equal(data["state"], states[start].astype(data["state"].dtype)):
                raise ValueError("Policy input and recorded pre-action state disagree")
            actions.append(data["actions"][:end-start])
        chunks.append(dict(start=start, end=end, instruction=chunk["instruction"], guidance=chunk["guidance"]))
        covered = end
    actions = np.concatenate(actions) if actions else np.empty((0, 14), dtype=np.float64)
    action_hash = hashlib.sha256(actions.tobytes()).hexdigest()
    if covered != stop or actions.shape != (stop, 14) or action_hash != replay["action_sha256"]:
        raise ValueError("Executed actions differ from the replay used by the teacher")
    observers = sorted(int(p.stem.split("-")[1]) for p in origin.glob("observer-*.npz")
                       if int(p.stem.split("-")[1]) < stop)
    info = dict(schema="recovery-timeline-v2", policy_steps=stop, teacher_steps=teacher_steps,
                total_steps=stop+teacher_steps, policy_three_view_steps=[c["start"] for c in chunks],
                policy_observer_steps=observers, policy_action_sha256=action_hash,
                policy_condition=initial["condition"], goal=initial["goal"],
                seam_block_max_drift_m=replay["max_block_drift_m"], seam_qpos_max_error=replay["max_qpos_error"])
    return info, states, actions, trace, chunks


def write_prefix(archive, origin, payload):
    info, states, actions, trace, chunks = payload
    buf = BytesIO()
    np.savez_compressed(buf, state=states, action=actions, post_step_xyz_tcp_grip_qpos=trace)
    archive.writestr("timeline/policy.npz", buf.getvalue())
    archive.writestr("timeline/chunks.json", json.dumps(chunks, ensure_ascii=False).encode())
    for step in info["policy_observer_steps"]:
        name = f"observer-{step:04d}.npz"
        archive.write(Path(origin)/name, "recorded-prefix/"+name)
