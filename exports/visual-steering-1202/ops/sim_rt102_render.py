"""Is it safe to start a RoboScope native drawer camera only at the first cache miss?
Run check (CPU), render (SAPIEN), then policy (fixed width 16) in separate processes.
All output is isolated. This tests the fallback, never replaces a formal episode.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from sim_cpu79 import save
from sim_image79 import device, roboscope, Scene, setup, NAMES
from sim_live79 import ROOT, JOBS, EVALUATION, BANK, setting

TAG = 'cabinet-placement75-final-25000'
TAPE = EVALUATION/(TAG + BANK)/'formal/A'


def read(p):
    return json.loads(p.read_bytes())


def packets():
    cases = read(ROOT/'rt99/physics.json')['cases']
    for case in cases:
        missing = case['misses']
        if not missing:
            continue
        seed = case['seed']
        spec = read(ROOT/f'survey79/{seed}/events.json')
        with np.load(ROOT/f'rt102/poses/{seed}/frames.npz') as f:
            steps = f['steps'].tolist()
            assert steps == case['hits'] + missing
            frames = list(zip(steps, f['bodies'], f['cameras'], strict=True))
        yield seed, spec, frames, missing


def inputs():
    rows = []
    for seed, spec, frames, missing in packets():
        src = TAPE/f'seed-{seed}'
        chunks = list(map(json.loads, (src/'chunks.jsonl').read_bytes().splitlines()))
        assert [c['start'] for c in chunks] == [f[0] for f in frames]
        for call, c in enumerate(chunks, 1):
            step = c['start']
            if step not in missing:
                continue
            with np.load(src/f'input-{step:04d}.npz') as data:
                req = dict(task='put_object_cabinet', seed=seed, call=call,
                           noise_seed=c['noise_seed'], prompt_route=c['route'])
                assert np.array_equal(data['model_head'], data['head'])
                rows.append((seed, step, req, data['state'], c['instruction'],
                            np.stack([data['head'], *data['wrists']]), data['actions']))
    assert len(rows) == 11
    return rows


def render(dest):
    assert device() == 5
    startup = time.monotonic()
    scope = roboscope()
    import sapien
    engine, renderer = setup(sapien)
    report = dict(startup_s=time.monotonic()-startup, trials=[])
    for i, (seed, spec, frames, missing) in enumerate(packets()):
        # Same native material reconstruction and 32 spp. Recreate the scene for each run.
        for mode in (('late','full') if i % 2 else ('full','late')):
            scene = Scene(scope, 'fresh')
            start = time.monotonic()
            canvas, _ = scene.assign(spec)
            assert set(canvas.camera_names) == set(NAMES)
            order = [NAMES.index(n) for n in canvas.camera_names]
            created = time.monotonic()
            times = []
            images = {}
            for step, bodies, cameras in frames:
                if mode == 'late' and step not in missing:
                    continue
                t = time.monotonic()
                rgb, info = canvas.render(bodies, cameras[order])
                arr = np.stack([rgb[k] for k in NAMES])
                times.append(time.monotonic()-t)
                if step in missing:
                    images[str(step)] = arr
            end = time.monotonic()
            assert list(map(int, images)) == missing
            del canvas
            scene.release()
            row = dict(mode=mode, seed=seed, draws=len(times), build_s=created-start,
                       first_s=times[0], rest_s=sum(times[1:]), elapsed_s=end-start)
            print(row, flush=True)
            report['trials'].append(row)
            np.savez(dest/f'{seed}-{mode}.npz', **images)
            save(dest/'render.json', report)
    compare(dest, False)


def compare(dest, with_policy):
    rows = inputs()
    if with_policy:
        assert device() == 5
        import cabinet_policy73
        from sim_closed86 import error
        service = cabinet_policy73.policy(False)(JOBS/TAG, Path(setting('--pi05-rlinf-repo')),
                                                0, 16, 15, dest/'requests.jsonl')
    records = []
    try:
        for seed, step, req, state, text, ref, target in rows:
            rgb = dict(native=ref)
            for mode in ('full', 'late'):
                with np.load(dest/f'{seed}-{mode}.npz') as f:
                    rgb[mode] = f[str(step)]
                    assert rgb[mode].shape == ref.shape and rgb[mode].dtype == ref.dtype
            result = dict(seed=seed, step=step, equal_late_full=bool(np.array_equal(rgb['full'],rgb['late'])))
            for key, x in rgb.items():
                delta = np.abs(x.astype(np.int16)-ref)
                result[key] = dict(mae=delta.mean((1,2,3)).tolist(), pixels=int(np.any(delta,axis=-1).sum()))
                if with_policy:
                    obs = dict(main_images=x[:1], wrist_images=x[1:][None], states=state[None],
                               extra_view_images=None, task_descriptions=[text], _collection_request=req.copy())
                    prediction = service.predict(obs)['action']
                    result[key].update(error(prediction, target))
                    if key == 'native':
                        assert result[key]['exact']
            records.append(result)
            save(dest/('actions.json' if with_policy else 'views.json'), records)
    finally:
        if with_policy:
            service.close()
    print('frame sets',len(records),'late vs full exact',sum(r['equal_late_full'] for r in records),flush=True)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'check':
        print([(s,t,r['prompt_route']) for s,t,r,*_ in inputs()])
    elif mode == 'render':
        out = Path(sys.argv[2])
        out.mkdir(exist_ok=False)
        render(out)
    elif mode == 'policy':
        compare(Path(sys.argv[2]), True)
    else:
        raise ValueError(mode)
