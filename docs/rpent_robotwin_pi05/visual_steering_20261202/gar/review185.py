"""CPU-only, blinded GAR draft review. python review185.py MID OUT [--kin FILE]."""
import argparse
import json
import os
from pathlib import Path
import secrets
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'baselines183'))
from agent185 import PAIRS, read_case
from arm183 import load
from tools183 import TOOL, angles, measured, observe, pear_state


VIEWS = ('head.png', 'left_wrist.png', 'right_wrist.png', 'draft.png')
ARMS = ('left', 'right')
COLORS = ((255, 166, 23), (27, 229, 255))
COMMON = """Review one unexecuted dual-arm GAR draft. Images 1-3 are current head, left wrist and right wrist RGB.
Image 4 overlays the planned finger-pad center paths on the same head view. Orange = left, cyan = right.
Dots mark 20-step intervals. Numbered bars show the jaw axis at a commanded threshold crossing, C closing, O opening.
The observed pose comes from robot proprioception. Opening is the commanded fraction, 0 closed and 1 open.
Do not assume an object will move with a hand. Check approach, wrist orientation, contact and release timing.
Accept v1 or edit only the necessary slots. No motion is executed by this review. Slots 1..160 count from the current observation."""
SYSTEM = {
    'fast': """World x right, y forward, z up. Rows use xyz metres, pitch/yaw/roll degrees, opening, head pixel u/v.
Return one Python call in a fenced python block. Use draft.accept("v1") or draft.edit("v1", points).
Give at most four points, each a dict with slot, arm ("left" or "right"), and either absolute xyz
(optionally pitch, yaw, roll) or opening. Unspecified fields are unconstrained. No other calls.""",
    'pear': """Robot x forward, y left, z up. Rows use xyz cm, roll/pitch/yaw radians, opening, head pixel u/v.
End with one fenced json block. Return {"version":"v1","decision":"accept"} or a single edit.
For edit set version, decision="edit", slot, arm ("left" or "right") and exactly one of delta_cm [x,y,z],
delta_rpy_rad [roll,pitch,yaw] or absolute opening. Deltas are relative to the planned pose at that slot."""
}


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')


def project(points, K, E):
    # Same world-to-CV convention as example178.py, original (320,240) pixels.
    flat = points.reshape(-1, 3)
    x = np.c_[flat, np.ones(len(flat))] @ E[:3].T @ K.T
    if not (x[:, 2] > 0).all():
        raise ValueError('planned points behind camera')
    return (x[:, :2] / x[:, 2:3]).reshape(*points.shape[:-1], 2)


def overlay(head, uv, bars, events, path):
    image = Image.fromarray(head).resize((640, 480), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(image)
    for hand, color in enumerate(COLORS):
        points = [tuple(map(int, q)) for q in np.rint(2 * uv[:, hand])]
        draw.line(points, fill='black', width=6)
        draw.line(points, fill=color, width=3)
        for x, y in points[20::20]:
            draw.ellipse((x-4, y-4, x+4, y+4), fill=color, outline='black')
        for slot, state in events[hand]:
            x, y = points[slot]
            ends = [tuple(map(int, q)) for q in np.rint(2 * bars[slot, hand])]
            draw.line(ends, fill='black', width=6)
            draw.line(ends, fill=color, width=3)
            if 0 <= x < image.width and 0 <= y < image.height:
                a = min(601, max(0, x + (7 if hand else -43)))
                b = min(460, max(0, y + (-21 if state == 'C' else 5)))
                draw.rectangle((a, b, a+37, b+17), fill='black', outline=color)
                draw.text((a+4, b+2), f'{state}{slot}', fill=color)
    image.save(path)


def row(kind, pose, uv):
    p, r, op = pose
    if kind == 'fast':
        xyz = np.round(p, 4)
        rot = np.round(angles(r), 2)
    else:
        q = pear_state(p, r, op)
        xyz, rot = np.round(q[:3], 2), np.round(q[3:6], 4)
    return np.r_[xyz, rot, round(float(op), 3), np.round(uv, 1)].tolist()


def load_chat(folder, kind):
    """Load the four local PNGs as PIL images for a Transformers chat template."""
    messages = json.loads((Path(folder) / (kind + '.json')).read_bytes())
    for item in messages[1]['content']:
        if item['type'] == 'image':
            with Image.open(Path(folder) / item['image']) as image:
                item['image'] = image.convert('RGB')
    return messages


def render(folder, arms, text, t, rgb, state, draft, intr, extr):
    assert rgb.shape == (3, 240, 320, 3) and rgb.dtype == np.uint8
    assert state.shape == (40,) and draft.shape == (160, 14)
    assert np.isfinite(draft).all() and np.isfinite(state).all()
    folder.mkdir()
    for name, arr in zip(VIEWS[:3], rgb):
        Image.fromarray(arr).save(folder / name)
    # Initial poses are measured. Each later pose uses just the current draft.
    current = [measured(tcp, g) for tcp, g in zip(state[26:].reshape(2, 7), state[[6, 13]])]
    poses = [current] + [[observe(a, q) for a, q in zip(arms, line.reshape(2, 7))] for line in draft]
    xyz = np.array([[p[0] for p in pair] for pair in poses])
    rot = np.array([[p[1] for p in pair] for pair in poses])
    grip = np.array([[p[2] for p in pair] for pair in poses])
    # The bars show the closing axis at fixed scale, not a measured gap.
    uv = project(xyz, intr[0], extr[0])
    bars = project(xyz[:, :, None] + rot[:, :, None, :, 1] * np.array([-.035, .035])[:, None],
                   intr[0], extr[0])
    events, slots = [], {1, *range(20, 161, 20)}
    for i in range(2):
        closed = grip[:, i] < .5
        changes = np.flatnonzero(closed[1:] != closed[:-1]) + 1
        events.append([(int(k), 'C' if closed[k] else 'O') for k in changes])
        slots.update([int(xyz[1:, i, 2].argmin()) + 1, int(xyz[1:, i, 2].argmax()) + 1])
        for k in changes:
            slots.update(int(s) for s in (k-6, k, k+6) if 1 <= s <= 160)
    overlay(rgb[0], uv, bars, events, folder / VIEWS[-1])
    np.savez_compressed(folder / 'visible.npz', rgb=rgb, state=state, proposal=draft,
                        intrinsic=intr, extrinsic=extr, xyz=xyz, rotation=rot, opening=grip, uv=uv)
    header = (f'Task: {text}\nExecuted {t} commands. Remaining budget {700-t}. Draft v1. '
              f'Crossings left/right {json.dumps(events)}.\n'
              'Rows are [slot, left, right]. Slot 0 is observed. Other rows are predictions. '
              'Pixels use original head resolution 320 x 240. Bars show direction only.\n')
    for kind, system in SYSTEM.items():
        rows = [[k, *[row(kind, poses[k][h], uv[k, h]) for h in range(2)]] for k in [0] + sorted(slots)]
        content = [{'type': 'image', 'image': f} for f in VIEWS]
        content.append({'type': 'text', 'text': header + '\n'.join(json.dumps(r, separators=(',', ':')) for r in rows)})
        dump(folder / (kind + '.json'), [{'role': 'system', 'content': COMMON + '\n' + system},
                                        {'role': 'user', 'content': content}])
    # Independent check against measured TCPs at the CURRENT observation only.
    q = state[14:26].reshape(2, 6)
    return max(float(np.linalg.norm(arm.compute(x, TOOL)[0] - p[0])) for arm, x, p in zip(arms, q, current))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mid', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--kin', type=Path, default=os.environ.get('GAR185_KIN', HERE / 'kinematics.npz'))
    args = p.parse_args()
    arms = load(args.kin)
    public, private = args.out / 'inputs', args.out / 'answers'
    public.mkdir(parents=True, exist_ok=False)
    private.mkdir(mode=0o700)
    jobs = [(seed, k) for pair in PAIRS for seed in pair for k in (0, 1)]
    secrets.SystemRandom().shuffle(jobs)
    answers, errors = {}, []
    for seed, k in jobs:
        src = args.mid / 'autonomous' / '100000' / '0' / '5' / str(seed)
        if not src.is_dir():
            src = args.mid / 'autonomous' / str(seed)
        meta = json.loads((src / 'result.json').read_bytes())
        t = 160 * k
        assert meta['seed'] == seed and meta['calls'][k]['start'] == t and meta['calls'][k]['raw'] == [k, k+1]
        key = secrets.token_hex(6)
        with np.load(src / 'tape.npz', allow_pickle=False) as z:
            error = render(public / key, arms, meta['text'], t, z['images'][k], z['states'][t],
                           z['raw'][k], z['intrinsic'][k], z['extrinsic'][k])
        answers[key] = dict(seed=seed, t=t)
        errors.append(error)
    # Outcome reads are isolated from render() and never included in inputs.
    scores = {str(seed): read_case(args.mid, seed) for pair in PAIRS for seed in pair}
    peak = round(1000 * max(errors), 4)
    dump(private / 'index.json', dict(scoring_only=True, mapping=answers, pairs=PAIRS, scores=scores,
                                     max_measured_fk_error_mm=peak))
    assert len(answers) == 28
    if peak > 2:
        raise ValueError(f'check kinematics.npz against current measured TCP, max difference {peak} mm')
    dump(public / 'index.json', list(answers))
    print(json.dumps(dict(inputs=len(answers), chats=len(answers)*2, max_measured_fk_error_mm=peak)))


if __name__ == '__main__':
    main()
