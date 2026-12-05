"""Read the corrected expert examples through the packaged consumer and check their targets."""
import json
import zipfile
import numpy as np
from PIL import Image, ImageDraw
from pathlib import Path


def verify_frames(root, output, source_manifest, sources):
    from read_expert_release import read_frame
    cases = json.loads((Path(__file__).resolve().parents[1]/'data/expert_anchor_evidence.json').read_bytes())
    sheet = Image.new('RGB', (3*224, len(cases)*193), '#f4f6f8')
    draw, checks = ImageDraw.Draw(sheet), []
    for i, case in enumerate(cases):
        task, ep = case['task'], case['episode']
        f = f'episode_{ep:06d}.json'
        cfg = sources[task]
        path = Path(cfg['canonical_root'])
        info = json.loads((path/'meta/info.json').read_bytes())
        pq = path/info['data_path'].format(episode_chunk=ep//info['chunks_size'], episode_index=ep)
        record = json.loads((source_manifest.parent/'target-review-1205'/task/f).read_bytes())
        evidence = record['calibrated_target_review']
        with zipfile.ZipFile(root/'tasks'/(task+'.zip')) as z:
            label = json.loads(z.read(f'episode_{ep:06d}/label.json'))
        stages = label['segments']
        if 'pad_center_world' in evidence:
            frames = [s['start_frame'] for s in stages[:3]]
            expected = [evidence['native_uv'], evidence['native_uv'], None]
        else:
            endpoints = evidence['endpoints']
            frames = [v['frame'] for v in endpoints]
            expected = [v['native_uv'] for v in endpoints]
        sample_frames = {0:0, 1:1, len(frames)-1:2}
        for j, (frame, xy) in enumerate(zip(frames,expected)):
            item = read_frame(root, task, ep, frame, parquet=pq)
            targets = [g for g in item['guidance']['event_points'] if g['kind']=='target']
            if xy is None:assert targets == []
            else:
                assert len(targets)==1
                goal = targets[0]
                h,w = item['head'].shape[:2]
                outside = not (0<=xy[0]<320 and 0<=xy[1]<240)
                assert goal['outside_image']==outside
                if outside:assert goal['direction_only'] and goal['edge_direction']=='top'
                error = float(np.linalg.norm(np.asarray(goal['uv'])*[320/w,240/h] - xy))
                if error > 6:raise ValueError(f'Wrong released target: {task}/{ep}/{frame}: {error}')
            if j in sample_frames:
                x,y = sample_frames[j]*224,i*193
                draw.text((x+4,y+3),f'{task} #{ep} f{frame}', fill='#17232f')
                thumb=Image.fromarray(item['marked']);thumb.thumbnail((224,168))
                sheet.paste(thumb,(x,y+19))
        checks.append(dict(task=task,episode=ep,frames=frames))
    sheet.save(output/'calibrated-targets.jpg',quality=92)
    return checks
