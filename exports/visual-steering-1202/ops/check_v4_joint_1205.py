"""Build the two reviewed natural recoveries once and check the original SFT data loader on CPU."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
O=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50/natural-recovery-examples-1205')
PY='/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python'
TASKS=['beat_block_hammer','grab_roller']
OUT=O/'joint-task-goal-v4'
ENV=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',
         XLA_PYTHON_CLIENT_PREALLOCATE='false',PYTHONPATH=str(B/'rlinf'),
         OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1')


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    started=time.time()
    os.environ.update(ENV)
    manifest=json.loads((O/'source_manifest.json').read_text())
    assert set(TASKS)<=set(source['name'] for source in manifest['sources'])
    labels={task:json.loads((O/'annotations'/task/'episode_000000.json').read_text()) for task in TASKS}
    for task,label in labels.items():
        assert label['task']==task and label['episode_index']==0
        assert label.get('visual_review_version')=='task_goal_v4'
        assert not label.get('visual_semantics_pending') and not label.get('target_review_pending')
    command=[PY,'-uB',str(B/'data/robotwin50_pipeline.py'),'build',
             '--manifest',str(O/'source_manifest.json'),'--annotations',str(O/'annotations'),
             '--tasks',*TASKS,'--limit-per-task','1','--output',str(OUT),'--resume']
    subprocess.run(command,env=ENV,cwd=B,check=True)  # One build only; no second resume probe.
    build=json.loads((OUT/'SAMPLE_COMPLETE.json').read_text())
    assert build['episodes']==2 and build['point_contract']=='task_goal_v4'

    import numpy as np
    import pyarrow.parquet as pq
    sys.path.insert(0,str(B/'data'))
    from build_visual_pair import HEAD,decode_image
    from robotwin50_language import training_text
    info=json.loads((OUT/'meta/info.json').read_text())
    texts={row['task_index']:row['task'] for row in read_jsonl(OUT/'meta/tasks.jsonl')}
    contracts=[]
    for receipt in read_jsonl(OUT/'episodes_manifest.jsonl'):
        episode=receipt['episode_index'];task=receipt['source']
        source=pq.read_table(receipt['canonical_parquet'])
        path=OUT/info['data_path'].format(episode_chunk=episode//info['chunks_size'],episode_index=episode)
        joint=pq.read_table(path)
        assert source.num_rows==joint.num_rows==receipt['frames']
        assert json.loads((OUT/'annotations'/f'episode_{episode:06d}.json').read_text())==labels[task]
        hashes={}
        for key,name in [('observation.state','state'),('action','action')]:
            old=np.asarray(source[key].to_pylist(),dtype=np.float32)
            new=np.asarray(joint[key].to_pylist(),dtype=np.float32)
            assert old.shape==(joint.num_rows,14) and np.array_equal(old,new), (task,key)
            hashes[name]=hashlib.sha256(new.tobytes()).hexdigest()
            assert hashes[name]==receipt[name+'_sha256']
        for key in ('observation.images.cam_left_wrist','observation.images.cam_right_wrist'):
            assert source[key].equals(joint[key]), (task,key)
        sidecar=read_jsonl(OUT/'labels'/f'episode_{episode:06d}.jsonl')
        assert len(sidecar)==joint.num_rows
        ids=joint['task_index'].to_pylist()
        for frame,row in enumerate(sidecar):
            assert row['frame_index']==frame
            assert texts[ids[frame]]==training_text(row['original_instruction'],row['instruction'])
        sample=next(row for row in sidecar if row['guidance']['event_points'])
        frame=sample['frame_index']
        source_root=Path(next(c['canonical_root'] for c in manifest['sources'] if c['name']==task))
        raw=decode_image(source[HEAD][frame].as_py(),source_root)
        marked=decode_image(joint[HEAD][frame].as_py(),OUT)
        changed_pixels=int(np.any(raw!=marked,axis=-1).sum())
        assert changed_pixels>0, task
        contracts.append(dict(task=task,episode_index=episode,frames=joint.num_rows,
            point_contract='task_goal_v4',state_action_equal=True,wrists_equal=True,
            all_joint_language_equal=True,state_sha256=hashes['state'],action_sha256=hashes['action'],
            visual_sample=dict(frame=frame,changed_pixels=changed_pixels,
                text=texts[ids[frame]],guidance=sample['guidance'])))

    # Inherit the established CPU acceptance packing, not the formal batch-32 training config.
    config=B/'training/config/sidney_v4_joint_loader_1205.yaml'
    config.write_text('defaults:\n  - sidney_visual_acceptance\n  - _self_\ndata:\n  train_data_paths: '+str(OUT)+'\n')
    loader_receipt=B/'results/v4-joint-loader-1205.json'
    loader_receipt.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run([PY,'-uB',str(B/'training/verify_sft.py'),'--config',str(config),
                    '--mode','data','--device','cpu','--output',str(loader_receipt)],
                   env=ENV,cwd=B,check=True)
    result=dict(started=started,finished=time.time(),dataset=str(OUT),build_invocations=1,
        cuda_visible_devices=ENV['CUDA_VISIBLE_DEVICES'],mode='data_only_no_model_or_training',
        build=build,contracts=contracts,loader=json.loads(loader_receipt.read_text()))
    output=B/'results/v4-joint-check-1205.json'
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(dict(output=str(output),**result),ensure_ascii=False))


if __name__=='__main__':
    main()
