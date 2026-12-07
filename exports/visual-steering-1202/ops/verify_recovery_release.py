"""Check every exported frame index and compare real source actions and images at phase boundaries."""
from collections import Counter, defaultdict
import gzip
import io
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
from PIL import Image

from package_recovery_snapshot import BASE, DATA, STAGE, dump, freeze, read
sys.path[:0]=[str(BASE/'inference'),str(BASE/'data')]
from read_recovery_release import read_frame


def verify():
    groups=defaultdict(Counter)
    samples=0;aligned=0;episodes=0;known_training_comparisons=0
    audit_examples=[]
    for item in freeze():
        task,seed,run=item['task'],item['seed'],Path(item['run'])
        prefix=None
        labels=json.loads(gzip.decompress((STAGE/'labels'/task/f'seed-{seed}.json.gz').read_bytes()))
        rows=labels['frames'];source=labels['annotation_source']
        assert labels['segments'][0]['start_frame']==0 and labels['segments'][-1]['end_frame']==len(rows)-1
        assert all(a['end_frame']+1==b['start_frame'] for a,b in zip(labels['segments'],labels['segments'][1:]))
        with zipfile.ZipFile(STAGE/'episodes'/task/f'seed-{seed}.zip') as z:
            steps=[json.loads(line) for line in z.read('steps.jsonl').splitlines()]
            outcome=json.loads(z.read('outcome.json'))
            assert not outcome['initial_policy_success'] and not outcome['intervention_success'] and outcome['native_success']
            assert len(steps)==len(rows)==outcome['frames']
            prefix=outcome['prefix_frames']
            assert prefix==labels['prefix_frames'] and len(steps)-prefix==labels['repair_frames']
            names=set(z.namelist())
            for i,(s,ann) in enumerate(zip(steps,rows)):
                assert s['arrays'] in names and s['frame']==ann['frame_index']==i
                assert s['phase']==('prefix_replay' if i<prefix else 'teacher')
                assert ann['instruction'].strip() and ann['original_instruction'].strip() and ann['subtask_id']
                points=(ann.get('guidance') or {}).get('event_points',[])
                groups[source]['with_point']+=bool(points)
                if s['phase']=='teacher':
                    groups[source]['repair_with_point']+=bool(points)
                    groups[source]['repair_frames']+=1
                    groups[source]['named_repair_phase']+=ann.get('semantic_phase') not in ('recorded_corrective_instruction',None)
                groups[source]['frames']+=1
            assert steps[-1]['native_success'] is True
            for idx in sorted({0,max(0,prefix-1),prefix,len(steps)-1}):
                member=steps[idx]['arrays']
                src=(run/'native_steps'/member).read_bytes()
                assert z.read(member)==src
                row=read_frame(STAGE,task,seed,idx)
                with np.load(io.BytesIO(src),allow_pickle=False) as original:
                    for cam in ('head','left_wrist','right_wrist'):
                        assert np.array_equal(row['raw'][cam],original[cam])
                    assert np.array_equal(row['state'],original['qpos_target14'])
                    assert np.array_equal(row['action'],original['action14'])
                samples+=1
            aligned+=len(steps);episodes+=1
        if source=='expert_pipeline_reviewed':
            root=DATA/'collected-random-review-1206'/f'recovered-{task}-{seed}'
            training=root/read(root/'finished.json').get('joint_directory','joint')/'data/chunk-000/episode_000000.parquet'
            if training.is_file() and known_training_comparisons<4:
                import pyarrow.parquet as pq
                t=pq.read_table(training,columns=['observation.images.cam_high','observation.state','action'])
                idx=prefix
                packaged=read_frame(STAGE,task,seed,idx)
                im=np.asarray(Image.open(io.BytesIO(t['observation.images.cam_high'][idx].as_py()['bytes'])).convert('RGB'))
                assert np.array_equal(im,packaged['marked_head']), (task,seed,idx,t.column_names,'training image')
                assert np.allclose(t['observation.state'][idx].as_py(),packaged['state'])
                assert np.allclose(t['action'][idx].as_py(),packaged['action'])
                known_training_comparisons+=1
                audit_examples.append(dict(task=task,seed=seed,frame=idx,exact_training_image=True))
    report=dict(episodes=episodes,aligned_frames=aligned,lossless_source_spots=samples,
                exact_training_image_examples=audit_examples,source_groups=dict(groups))
    dump(BASE/'results/recovery-release-verification-1207.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':verify()
