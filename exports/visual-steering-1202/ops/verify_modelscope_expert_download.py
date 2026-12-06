"""Read and render one expert frame from only the anonymously downloadable ModelScope files."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import zipfile

import numpy as np
import requests

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE / 'data'), str(BASE / 'inference')]
from read_expert_release import read_frame

REPO = 'yutenjiNyamu/RoboTwin50-Visual-Language-Steering'
URL = 'https://www.modelscope.cn/datasets/' + REPO
BUNDLE = 'expert/robotwin50-expert-visual-v0.1.1.zip'


def fetch(session, path, target):
    with session.get(f'{URL}/resolve/master/{path}', stream=True, timeout=(20, 120)) as response:
        response.raise_for_status()
        digest = hashlib.sha256()
        with target.open('wb') as writer:
            for chunk in response.iter_content(1 << 20):
                writer.write(chunk)
                digest.update(chunk)
    return digest.hexdigest()


def check(workspace, manifest_path):
    session = requests.Session()
    session.trust_env = False
    index_file = workspace / 'index.json'
    fetch(session, 'index.json', index_file)
    index = json.loads(index_file.read_bytes())
    files = index['files']
    cameras = {p: n for p, n in files.items() if p.startswith('expert/cameras/')}
    assert (len(cameras), index['expert_episodes'], index['expert_frames']) == (50, 2500, 549787)
    camera_path = min(cameras, key=cameras.get)
    task = Path(camera_path).stem
    verification_path = workspace / 'verification.json'
    fetch(session, 'expert/verification.json', verification_path)
    evidence = json.loads(verification_path.read_bytes())
    bundle = workspace / 'labels.zip'
    assert fetch(session, BUNDLE, bundle) == evidence['bundle_sha256']
    camera = workspace / 'camera.zip'
    source_hash = fetch(session, camera_path, camera)
    assert camera.stat().st_size == files[camera_path] and bundle.stat().st_size == files[BUNDLE]
    with zipfile.ZipFile(bundle) as archive:
        for name in ('manifest.json', 'tasks/' + task + '.zip'):
            target = workspace / name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(archive.read(name))
    manifest = json.loads((workspace / 'manifest.json').read_bytes())
    group = next(g for g in manifest['tasks'] if g['task'] == task)
    assert source_hash == group['native_sha256']
    episode = group['episodes'][0]
    ep, frame = episode['episode'], episode['frames'] // 2
    row = read_frame(workspace, task, ep, frame, native_zip=camera)
    assert row['prompt'] and row['state'].shape == row['action'].shape == (14,)
    for view in ('head', 'left_wrist', 'right_wrist', 'marked'):
        assert row[view].shape[2] == 3 and row[view].shape[:2] == tuple(group['frame_size_wh'][::-1])
    result = dict(tasks=len(cameras), episodes=index['expert_episodes'], frames=index['expert_frames'],
                  task=task, episode=ep, frame=frame, camera_sha256=source_hash,
                  bundle_sha256=evidence['bundle_sha256'], views=['head', 'left_wrist', 'right_wrist', 'marked'],
                  state_dims=14, action_dims=14)
    if manifest_path:
        source = next(s for s in json.loads(manifest_path.read_bytes())['sources'] if s['name'] == task)
        root = Path(source['canonical_root'])
        info = json.loads((root / 'meta/info.json').read_bytes())
        rel = info['data_path'].format(episode_chunk=ep // info['chunks_size'], episode_index=ep)
        original = read_frame(workspace, task, ep, frame, parquet=root / rel)
        assert all(np.array_equal(row[k], original[k]) for k in (*result['views'], 'state', 'action'))
        result['pixel_exact_with_training_source'] = True
    return result


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('output', type=Path)
    args.add_argument('--source-manifest', type=Path)
    parsed = args.parse_args()
    with tempfile.TemporaryDirectory(dir=parsed.output.parent) as temp:
        record = check(Path(temp), parsed.source_manifest)
    parsed.output.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record), flush=True)
