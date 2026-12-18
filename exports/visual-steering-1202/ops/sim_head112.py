"""Isolated RoboDojo sensor A/B. One shard by default. Never resize a live observation."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

from sim_template80 import SRC, OPS, harness

HOME = SRC.parent.parent
NAMES = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')


def configure(table, width):
    # Equivalent to RoboScope camera-sizes for this rig. Only the head is Gemini.
    assert width in (320, 640)
    assert table.GEMINI_345LG['resolution'] == table.D435['resolution'] == (640, 480)
    if width == 320:
        table.GEMINI_345LG = dict(table.GEMINI_345LG, resolution=(320, 240))


def geometry(cm, capture, width):
    records = {}
    for j, name in enumerate(cm.camera_names[0]):
        view = capture.tiled_cameras[j]
        w = width if name == 'cam_head' else 640
        sz = [w, w*3//4]
        assert list(view.camera_resolution) == sz
        assert all(row[j] == name for row in cm.camera_names)
        assert all(list(row[j]._resolution) == sz for row in cm.cameras)
        shape = list(capture._output_buffers[j]['rgb'].shape)
        assert shape == [len(cm.cameras), sz[1], w, 4]
        records[name] = dict(tile=sz, sheet=list(view.tiled_resolution), rgba=shape,
                             K=cm.get_camera_intrinsics(j).tolist())
    assert set(records) == set(NAMES)
    return records


def worker():
    import native_entry
    from sim_template80 import worker as run
    cfg = json.loads(Path(os.environ['DOJO_GRPO_NATIVE_CONFIG']).read_bytes())
    sys.path.insert(0, cfg['repo'])
    from env_cfg.camera import template
    assert Path(template.__file__).resolve() == Path(cfg['repo']).resolve()/'env_cfg/camera/template.py'
    assert 'env.camera_manager.camera_manager' not in sys.modules
    width = int(os.environ['SIM112_HEAD'])
    configure(template, width)
    reset = native_entry.NativeLoop.reset
    def verified(loop, *a, **kw):
        x = reset(loop, *a, **kw)
        assert list(x['obs']['main_images'].shape[1:]) == [width*3//4, width, 3]
        assert list(x['obs']['wrist_images'].shape[1:]) == [2, 480, 640, 3]
        import carb
        record = geometry(loop.env.camera_manager, loop.env.capture_manager, width)
        record['render'] = {k:carb.settings.get_settings().get(k) for k in
                            ('/rtx/post/aa/op','/rtx/post/dlss/execMode')}
        (loop.output/'camera112.json').write_text(json.dumps(record))
        return x
    native_entry.NativeLoop.reset = verified
    run()


def compare_arrays(a, b):
    """Downsample the reference for reporting only. No resizing in the worker."""
    import numpy as np
    assert set(a.keys()) == set(b.keys())
    changed, image_mae = [], {}
    for k in a.keys():
        x, y = a[k], b[k]
        if k.endswith('_main_images') and x.shape != y.shape:
            assert x.shape[1:] == (480,640,3) and y.shape[1:] == (240,320,3)
            x = ((x.reshape(len(x),240,2,320,2,3).sum((2,4),dtype=np.uint16)+2)//4).astype('u1')
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(k)
        if k.endswith('_images'):
            image_mae[k] = float(np.abs(x.astype('f') - y).mean())
        elif not np.array_equal(x,y):
            changed.append(k)
    return dict(non_image_changes=changed, image_mae=image_mae)


def compare(route, ref, trial):
    import numpy as np
    old, new = [json.loads((p/'worker/measurement.json').read_bytes()) for p in (ref,trial)]
    with np.load(ref/'worker/observations.npz') as a, np.load(trial/'worker/observations.npz') as b:
        record = compare_arrays(a,b)
    record['metadata_changes'] = [k for k in ('ids','renderer','prompts','steps','digest') if old[k]!=new[k]]
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('check','run'))
    p.add_argument('route', choices=('DE','DG'))
    p.add_argument('--full', action='store_true')
    p.add_argument('--reverse', action='store_true')
    args = p.parse_args()
    sys.path.insert(0,str(SRC))
    from sim_width65 import s
    from sim_split70 import plan
    key = args.route
    n = (7 if key == 'DE' else 6) if args.full else 1
    root = HOME/f'camera112-{key}-{time.time_ns()}'
    before = s.bound
    runs = {}
    for width in ((320,640) if args.reverse else (640,320)):
        d = Path(f'{root}-{width}')
        def launch(cmd, env, *a):
            cmd = list(cmd)
            cmd[cmd.index(OPS/'sim_template80.py')] = Path(__file__).resolve()
            return before(cmd, dict(env, SIM112_HEAD=str(width),
                                   PYTHONPATH=env['PYTHONPATH']+os.pathsep+str(OPS)), *a)
        with patch.object(s,'bound',launch), patch.object(s,'compare',compare):
            harness(d,key,'reference',n,args.action=='check')
        runs[width] = d
    if args.action == 'check':
        a,b = [s.read(d/'controls.json') for d in runs.values()]
        assert a == b and len(a) == n
        print('Prepared', key, n, 'shards, no simulator started')
        return
    result = {}
    for w,d in runs.items():
        waves = [s.read(d/f'{key}-full-{i}/result.json') for i in range(len(plan(key,n)))]
        result[w] = dict(seconds=sum(x['seconds'] for x in waves),
                         peak_mib=max(x['peak_mib'] for x in waves), directory=d.name)
    pairs = []
    for i,count in enumerate(plan(key,n)):
        for j in range(count):
            a,b = [runs[w]/f'{key}-full-{i}/{j}/case' for w in (640,320)]
            pairs.append(compare(key,a,b))
    result['paired'] = pairs
    s.save(root.with_suffix('.json'), result)
    print(json.dumps(result))


if __name__=='__main__':
    if 'SIM112_HEAD' in os.environ:
        worker()
    else:
        main()
