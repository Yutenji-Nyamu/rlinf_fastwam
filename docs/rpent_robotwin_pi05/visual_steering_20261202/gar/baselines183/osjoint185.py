"""One frozen clean RT2 cabinet episode with yunbeiz/OraSim@025add44.

Run in the existing 183 SIM environment. --python names the separate OraSim
interpreter. OSJOINT_PYTHONPATH can add its dependency overlays, e.g. lerobot/src.
--preflight uses only the policy process and a synthetic RGB/state observation.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np


REVISION = '025add4400ecd62e43cdffa57d729c11cbff2846'
CAMERAS = ['observation.images.cam_' + name for name in ('high', 'left_wrist', 'right_wrist')]
SETTINGS = dict(samples=8, temperature=1.0, adaptive=False, medoid=False)


def config_check(folder):
    cfg = json.loads((folder / 'config.json').read_bytes())
    recipe = json.loads((folder / 'ora_ft_config.json').read_bytes())
    codec = cfg['action_codec_config']
    assert recipe['space'] == 'joint14' and recipe['action_start_offset'] == 0
    assert cfg['n_history_steps'] == 1 and not cfg['use_relative_actions']
    assert codec['action_dim'] == 14 and codec['chunk_length'] == cfg['chunk_size'] == 5
    assert codec['latent_positions'] * codec['fsq_groups'] == 10
    assert [k for k in cfg['input_features'] if k.startswith('observation.images.')] == CAMERAS
    # The released full checkpoint carries the joint codec. Matching source
    # ids let LeRobot load it in place rather than downloading a new one.
    assert codec['source'] == cfg['action_codec'] == recipe['codec']
    return cfg


def advance(engine, request_type, combine, plans, frame, state, task, seed, t):
    req = request_type(session='cabinet', images=tuple(frame), state=state,
                       task=task, reset=t == 0, seed=seed + t)
    (chunk, codes), = engine.step([req])
    # OraEngine._absolute has already added the CURRENT joints exactly once
    # after averaging the eight decoded samples. The grippers are absolute.
    if chunk.shape != (5, 14) or len(codes) != 10 or not np.isfinite(chunk).all():
        raise ValueError('invalid joint14 response')
    plans[:] = [(s, c) for s, c in plans if s + len(c) > t] + [(t, chunk)]
    action = combine(plans, t, execute=1, ensemble=0.0)[0]
    return chunk, codes, action


def emit(data):
    print('OSJOINT185 ' + json.dumps(data, allow_nan=False), flush=True)


def worker(a):
    cfg = config_check(a.weights)
    from ora_ft.client import combine
    from ora_ft.engine import OraEngine, Request
    import torch

    engine = OraEngine(str(a.weights), device='cuda:0', **SETTINGS)
    assert engine.markov and engine.space == 'joint14' and not engine.native
    assert engine.cameras == CAMERAS and engine.policy.action_codec.tokens_per_chunk == 10
    emit(dict(ready=True, source=REVISION, cameras=engine.cameras, top_k=cfg['action_top_k'],
              codec=cfg['action_codec'], history=1, execute=1, ensemble=0, **SETTINGS))
    stream, plans = sys.stdin.buffer, []
    while True:
        line = stream.readline()
        if not line:
            return
        msg = json.loads(line)
        shape = tuple(msg['shape'])
        frame = np.frombuffer(stream.read(int(np.prod(shape))), dtype=np.uint8).reshape(shape).copy()
        state = np.asarray(msg['state'], dtype=np.float32)
        t = msg['t']
        start = time.monotonic()
        with torch.inference_mode():
            chunk, codes, target = advance(engine, Request, combine, plans, frame, state,
                                           msg['text'], msg['seed'], t)
        # Upstream OraEngine returns only the first sample's token ids.
        emit(dict(t=t, seconds=time.monotonic()-start, target=target.tolist(),
                  chunk=chunk.tolist(), first_sample_codes=codes,
                  peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 3)))


class Policy:
    def __init__(self, a):
        env = {k: v for k, v in os.environ.items() if k not in
               ('LD_PRELOAD', 'VK_DRIVER_FILES', 'VK_ICD_FILENAMES', 'PYTHONHOME',
                'RLINF_OPENDW_GPU_SCOPE_MANIFEST', 'PYTHONPATH')}
        paths = [str(a.source), env.get('OSJOINT_PYTHONPATH', ''), str(a.source.parent / 'lerobot' / 'src')]
        env.update(PYTHONPATH=os.pathsep.join(filter(None, paths)), HF_HUB_OFFLINE='1',
                   TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', PYTHONNOUSERSITE='1')
        self.p = subprocess.Popen([a.python, '-Bu', Path(__file__).resolve(), '--worker',
                                  '--weights', a.weights], env=env,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def receive(self):
        for line in self.p.stdout:
            if line.startswith(b'OSJOINT185 '):
                return json.loads(line.split(b' ', 1)[1])
            print(line.decode(errors='replace').rstrip(), flush=True)
        raise RuntimeError(f'OraSim worker exited ({self.p.poll()})')

    def step(self, rgb, state, text, seed, t):
        assert rgb.dtype == np.uint8 and rgb.ndim == 4 and rgb.shape[0] == rgb.shape[-1] == 3
        assert state.shape == (14,) and np.isfinite(state).all()
        row = dict(shape=rgb.shape, state=state.tolist(), text=text, seed=seed, t=t)
        self.p.stdin.write((json.dumps(row) + '\n').encode())
        self.p.stdin.write(rgb.tobytes())
        self.p.stdin.flush()
        rec = self.receive()
        assert rec['t'] == t
        return rec

    def close(self):
        self.p.stdin.close()
        try:
            self.p.wait(15)
        except subprocess.TimeoutExpired:
            self.p.terminate()
            self.p.wait(10)


def play(a, net, info):
    from agent import start, Episode

    a.live = True
    bank = start(a)
    out = a.root / f'seed-{a.seed}'
    out.parent.mkdir(parents=True, exist_ok=True)
    ep = Episode(bank, a.seed, None, out, True, True)
    try:
        policy_s = 0.0
        robot = ep.t.robot
        limit = min(ep.step_lim, a.limit)
        for t in range(limit):
            # Exact source of RoboTwin get_obs()['joint_action']['vector'].
            state = np.asarray(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(),
                               dtype=np.float32)
            rgb = ep.frame()
            tic = time.monotonic()
            rec = net.step(rgb, state, ep.text, a.seed, t)
            policy_s += time.monotonic() - tic
            ep.log(observed=t, draw_seed=a.seed+t, state=state, **rec)
            ep.execute(np.asarray(rec['target'], dtype=np.float64)[None])
            if t % 25 == 0 or ep.stopped():
                print('OSJOINT', a.seed, t+1, 'rgb', rgb.shape, 'grips', ep.q[:, 6].tolist(),
                      'policy_s', round(policy_s, 2), 'peak_GiB', rec['peak_GiB'], flush=True)
            if ep.stopped():
                break
        ep.finish(model='OraSim/ora_robotwin', mode='joint14', controller='qpos', tuned=False,
                  settings=info, policy_s=round(policy_s, 3), step_cap=limit,
                  truncated=not ep.stopped() and len(ep.actions) == limit)
    finally:
        ep.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path)
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--weights', type=Path, default=Path.home() / 'gar183/models/osjoint')
    p.add_argument('--source', type=Path, default=Path(__file__).resolve().parent / 'OraSim')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--limit', type=int, default=700)
    p.add_argument('--preflight', action='store_true')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.worker:
        worker(a)
        return
    if not a.preflight and (a.root is None or a.limit <= 0):
        p.error('provide --root and a positive --limit')
    net = Policy(a)
    try:
        info = net.receive()
        print('READY', info, flush=True)
        if a.preflight:
            x = np.zeros((3, 240, 320, 3), np.uint8)
            state = np.zeros(14, np.float32)
            state[[6, 13]] = 1
            print('PREFLIGHT', net.step(x, state, 'put object cabinet', a.seed, 0), flush=True)
        else:
            play(a, net, info)
    finally:
        net.close()


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
