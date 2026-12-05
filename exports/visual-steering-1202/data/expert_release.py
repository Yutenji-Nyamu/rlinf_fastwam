"""Export an immutable RoboTwin50 expert annotation snapshot using the training path."""
import argparse
import hashlib
import io
import json
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from build_visual_pair import decode_image, encoded_png, prepare_source
from review_versions import review_is_current
from robotwin50_guidance import guidance_language_hint, shared_renderer
from robotwin50_language import training_text, validate_labels
from robotwin50_native import load_native
from robotwin50_pipeline import CAMS, frame_geometry


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def public_label(label):
    provenance = label.get('provenance', {})
    result = {k: label[k] for k in ('task', 'episode_index', 'segments', 'visual_review_version') if k in label}
    result['provenance'] = {k: provenance[k] for k in ('method', 'source_url', 'source_sha256', 'evidence_frames') if k in provenance}
    encoded = dump(result)
    if any(prefix in encoded for prefix in (b'/home/', b'/data/', b'/data2/', b'C:\\Users', b'Bearer ')):
        raise ValueError(f"Unexpected private path in {label['task']}:{label['episode_index']}")
    return result


def build_task(job):
    config, data, output = job
    name = config['name']
    source = prepare_source(config)
    scratch = output / 'shards'
    target, summary = scratch / (name + '.zip'), scratch / (name + '.json')
    if target.exists() and summary.exists():
        return read(summary)
    w, h = config['canonical_image_size_wh']
    reference_shape = np.empty((h, w, 3), dtype=np.uint8)
    native_archive = Path(config['native_archive'])
    source_hash = digest(native_archive)
    origin = config.get('provenance', {})
    expected = origin.get('expected_lfs_sha256')
    if expected and expected != source_hash:
        raise ValueError(f'{name} upstream archive SHA-256 mismatch')
    revision = origin.get('revision') or '9dc9299c163db059931898a9f0852098a61155a1'
    filename = origin.get('filename') or f'dataset/{name}/aloha-agilex_clean_50.zip'
    ids = sorted(int(row['episode_index']) for row in source['episodes'])
    if ids != list(range(50)):
        raise ValueError(f'{name} unexpected original episode IDs')
    episodes = []
    partial = target.with_suffix('.partial')
    with zipfile.ZipFile(partial, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as shard:
        for ep in ids:
            key = f'episode_{ep:06d}'
            # Read the frozen index, so a later review cannot silently change this release.
            snapshot = read(output / 'snapshot' / name / (key + '.json'))
            label, eligible = snapshot['label'], snapshot['eligible']
            path = source['root'] / source['info']['data_path'].format(episode_chunk=ep // source['info']['chunks_size'], episode_index=ep)
            table = pq.read_table(path, columns=['observation.state', 'action', 'task_index'])
            state = np.asarray(table['observation.state'].to_pylist(), dtype=np.float32)
            action = np.asarray(table['action'].to_pylist(), dtype=np.float32)
            native = load_native(config, ep, state, action)
            ids_text = table['task_index'].to_pylist()
            api_index = native['indices']
            row = dict(episode=ep, frames=len(state), reviewed=eligible, review_status=snapshot['status'])
            shard.writestr(key + '/label.json', dump(label))
            buffer = io.BytesIO()
            np.savez(buffer, state=state, action=action, native_frame=api_index)
            shard.writestr(key + '/qpos.npz', buffer.getvalue())
            if eligible:
                stages = validate_labels(label, name, ep, len(state))
                prompts, geometries, per_frame = {}, {}, []
                for stage_id, stage in enumerate(stages):
                    for f in range(stage['start_frame'], stage['end_frame'] + 1):
                        guidance = frame_geometry(native, f, stage, reference_shape, stages)
                        instruction = ' '.join(x for x in (stage['instruction'], guidance_language_hint(guidance)) if x)
                        prompt = training_text(source['tasks'][ids_text[f]], instruction)
                        pid = prompts.setdefault(prompt, len(prompts))
                        gid = geometries.setdefault(dump(guidance), len(geometries))
                        per_frame.append([stage_id, pid, gid])
                if len(per_frame) != len(state):
                    raise ValueError(f'{name}:{ep} stage coverage')
                shard.writestr(key + '/frames.json', dump(dict(prompts=list(prompts), guidance=[json.loads(g) for g in geometries], rows=per_frame)))
                if name == 'place_bread_skillet' and ep == 0:
                    # Canonical full episode preserves all three RGB streams exactly as consumed by the model.
                    shutil.copyfile(path, output / 'example-place_bread_skillet-000000.parquet')
                    imgs = pq.read_table(path, columns=[CAMS[0]])
                    check = min(135, len(state) - 1)
                    rgb = decode_image(imgs[CAMS[0]][check].as_py(), source['root'])
                    marked = shared_renderer().render_guidance(rgb, json.loads(list(geometries)[per_frame[check][2]]))
                    (output / 'example-marked.png').write_bytes(encoded_png(marked)['bytes'])
                    row['example_frame'] = check
            episodes.append(row)
    partial.replace(target)
    result = dict(task=name, frame_size_wh=[w,h], episodes=episodes, native_member=config['native_file_template'],
                  frame_alignment=config['frame_alignment'], source_url=f'https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/resolve/{revision}/{filename}',
                  native_sha256=source_hash, native_bytes=native_archive.stat().st_size, expert_source=config.get('source_url'))
    summary.write_bytes(dump(result))
    print(f'{name}: {sum(e["reviewed"] for e in episodes)}/{len(episodes)}', flush=True)
    return result


def freeze(configs, data, output):
    snapshot = output / 'snapshot'
    if (snapshot / 'COMPLETE').exists():
        return
    for config in configs:
        task = config['name']
        (snapshot / task).mkdir(parents=True, exist_ok=True)
        for ep in range(50):
            file = f'episode_{ep:06d}.json'
            label = read(data / 'annotations' / task / file)
            review = read(data / 'target-review-1205' / task / file)
            eligible = review_is_current(review, label, config) and not label.get('visual_semantics_pending')
            (snapshot / task / file).write_bytes(dump(dict(label=public_label(label), eligible=bool(eligible), status=review['status'])))
    (snapshot / 'COMPLETE').touch()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--version', choices=('0.1.0','0.1.1'), default='0.1.0')
    args = parser.parse_args()
    data, output = args.root, args.output
    configs = read(data / 'source_manifest.json')['sources']
    if len({c['name'] for c in configs}) != 50:
        raise ValueError('Expected 50 distinct expert tasks')
    (output / 'shards').mkdir(parents=True, exist_ok=True)
    freeze(configs, data, output)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = list(pool.map(build_task, [(c, data, output) for c in configs]))
    rows = [ep for t in tasks for ep in t['episodes']]
    manifest = dict(version=args.version, tasks=tasks, episodes=len(rows), reviewed=sum(e['reviewed'] for e in rows),
                    frames=sum(e['frames'] for e in rows), reviewed_frames=sum(e['frames'] for e in rows if e['reviewed']))
    (output / 'manifest.json').write_bytes(dump(manifest))
    if args.version == '0.1.1' and manifest['reviewed'] != 2500:
        raise ValueError('The complete expert release requires all 2500 current reviews')
    bundle = output / f'robotwin50-expert-visual-v{args.version}.zip'
    with zipfile.ZipFile(bundle.with_suffix('.partial'), 'w', zipfile.ZIP_STORED, strict_timestamps=False) as archive:
        archive.write(output / 'manifest.json', 'manifest.json')
        for t in tasks:
            archive.write(output / 'shards' / (t['task'] + '.zip'), 'tasks/' + t['task'] + '.zip')
        archive.write(Path(__file__).with_name('read_expert_release.py'), 'read_expert_release.py')
        archive.write(Path(__file__).parents[1] / 'inference/visual_guidance.py', 'visual_guidance.py')
        archive.write(Path(__file__).with_name('EXPERT_RELEASE.md'), 'README.md')
    bundle.with_suffix('.partial').replace(bundle)
    print(dump({k:v for k,v in manifest.items() if k!='tasks'}).decode(), flush=True)


if __name__ == '__main__':
    main()
