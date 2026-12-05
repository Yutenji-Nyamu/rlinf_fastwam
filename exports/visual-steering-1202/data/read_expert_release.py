"""Read a released episode and render one training input using a local camera source."""
import argparse
import hashlib
import io
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from visual_guidance import render_guidance


def fetch_native(root, task, cache):
    group = next(t for t in json.loads((root / 'manifest.json').read_bytes())['tasks'] if t['task'] == task)
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / (group['native_sha256'] + '.zip')
    if not archive.exists():
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as file:
            partial = Path(file.name)
            try:
                with urllib.request.urlopen(group['source_url'], timeout=120) as response:
                    shutil.copyfileobj(response, file)
            except BaseException:
                file.close()
                partial.unlink(missing_ok=True)
                raise
        try:
            with partial.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != group['native_sha256']:
                    raise ValueError('Downloaded archive differs from the pinned source')
            os.replace(partial, archive)
        finally:
            partial.unlink(missing_ok=True)
    return archive


def read_frame(root, task, episode, frame, *, parquet=None, native_zip=None):
    manifest = json.loads((root / 'manifest.json').read_bytes())
    group = next(t for t in manifest['tasks'] if t['task'] == task)
    episode_info = next(e for e in group['episodes'] if e['episode'] == episode)
    if not episode_info['reviewed']:
        raise ValueError(f'{task}/{episode} is in the pending-review split')
    if not 0 <= frame < episode_info['frames']:
        raise IndexError(frame)
    prefix = f'episode_{episode:06d}/'
    with zipfile.ZipFile(root / 'tasks' / (task + '.zip')) as shard:
        saved = json.loads(shard.read(prefix + 'frames.json'))
        stage, prompt, points = saved['rows'][frame]
        with np.load(io.BytesIO(shard.read(prefix + 'qpos.npz')), allow_pickle=False) as q:
            native_frame = int(q['native_frame'][frame])
            state, action = q['state'][frame], q['action'][frame]
    output = dict(task=task, episode=episode, frame=frame, native_frame=native_frame, stage=stage,
                  prompt=saved['prompts'][prompt], guidance=saved['guidance'][points], state=state, action=action)
    if parquet is not None:
        import pyarrow.parquet as pq
        columns = ['observation.images.cam_high', 'observation.images.cam_left_wrist', 'observation.images.cam_right_wrist']
        table = pq.read_table(parquet, columns=columns + ['observation.state','action'])
        if len(table) != episode_info['frames'] or not all(np.array_equal(a, table[k][frame].as_py()) for a,k in ((state,'observation.state'),(action,'action'))):
            raise ValueError('Parquet and release episode are not aligned')
        rgb = [np.asarray(Image.open(io.BytesIO(table[key][frame].as_py()['bytes'])).convert('RGB')) for key in columns]
    elif native_zip is not None:
        import cv2
        import h5py
        with native_zip.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != group['native_sha256']:
                raise ValueError('Native archive SHA-256 mismatch')
        with zipfile.ZipFile(native_zip) as archive:
            member = group['native_member'].format(episode_index=episode)
            with h5py.File(io.BytesIO(archive.read(member))) as h5:
                rgb = []
                for camera in ('head_camera', 'left_camera', 'right_camera'):
                    encoded = np.frombuffer(h5[f'observation/{camera}/rgb'][native_frame], dtype=np.uint8)
                    # Reproduce RoboTwin pi0/process_data.py and the existing LeRobot converter.
                    view = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                    view = cv2.resize(view, tuple(group['frame_size_wh']), interpolation=cv2.INTER_LINEAR)
                    ok, jpeg = cv2.imencode('.jpg', view)
                    if not ok:
                        raise ValueError(f'Cannot encode {camera} frame {native_frame}')
                    rgb.append(cv2.imdecode(jpeg, cv2.IMREAD_COLOR))
    else:
        return output
    output.update(head=rgb[0], left_wrist=rgb[1], right_wrist=rgb[2], marked=render_guidance(rgb[0],output['guidance']))
    return output


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--task', default='place_bread_skillet')
    p.add_argument('--episode', type=int, default=0)
    p.add_argument('--frame', type=int, default=135)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--parquet', type=Path)
    source.add_argument('--native-zip', type=Path)
    source.add_argument('--download-native', type=Path, metavar='CACHE_DIR')
    p.add_argument('--out', type=Path, default=Path('marked.png'))
    args = p.parse_args()
    native = fetch_native(args.root, args.task, args.download_native) if args.download_native else args.native_zip
    row = read_frame(args.root, args.task, args.episode, args.frame, parquet=args.parquet, native_zip=native)
    print(row['prompt'])
    print('state', row['state'].tolist(), 'action', row['action'].tolist())
    if 'marked' in row:
        Image.fromarray(row['marked']).save(args.out)
