"""Read a complete local recovery frame and render the annotated head-camera image."""
import argparse
import gzip
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from visual_guidance import render_guidance


def read_frame(root, task, seed, frame):
    root=Path(root)
    lab=json.loads(gzip.decompress((root/'labels'/task/f'seed-{seed}.json.gz').read_bytes()))
    if not 0<=frame<len(lab['frames']):raise IndexError(frame)
    annotation=lab['frames'][frame]
    with zipfile.ZipFile(root/'episodes'/task/f'seed-{seed}.zip') as archive:
        rows=archive.read('steps.jsonl').splitlines()
        step=json.loads(rows[frame])
        if len(rows)!=len(lab['frames']) or frame!=step['frame'] or frame!=annotation['frame_index']:
            raise ValueError('Label and physical frame indices differ')
        with np.load(io.BytesIO(archive.read(step['arrays'])),allow_pickle=False) as arrays:
            data={k:arrays[k].copy() for k in arrays.files}
    width,height=lab['coordinate_image_wh']
    head=data['head']
    if (head.shape[1],head.shape[0])!=(width,height):
        head=np.asarray(Image.fromarray(head).resize((width,height),Image.Resampling.BILINEAR))
    return dict(raw=data,phase=step['phase'],native_success_after_action=step['native_success'],
                instruction=annotation['instruction'],original_instruction=step['original_instruction'],
                guidance=annotation['guidance'],annotation_source=lab['annotation_source'],label_head=head,
                marked_head=render_guidance(head,annotation['guidance']),state=data['qpos_target14'],
                action=data['action14'],online_instruction=step['instruction'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('task');p.add_argument('seed',type=int);p.add_argument('frame',type=int)
    p.add_argument('--output',type=Path,default=Path('marked.png'))
    a=p.parse_args();row=read_frame(a.root,a.task,a.seed,a.frame)
    Image.fromarray(row['marked_head']).save(a.output)
    print(json.dumps({k:row[k] for k in ('phase','instruction','annotation_source','native_success_after_action')}))
