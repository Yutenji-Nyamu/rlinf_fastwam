"""Build the self-contained, reviewed ModelScope upload from the existing immutable release."""
import argparse
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

def read(p):
    return json.loads(p.read_bytes())

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as fp:
        for block in iter(lambda:fp.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def link(src,dst):
    dst.parent.mkdir(exist_ok=True,parents=True)
    if dst.exists():
        if not src.samefile(dst) and digest(src)!=digest(dst):raise ValueError(dst)
        return
    try:os.link(src,dst)
    except OSError:shutil.copyfile(src,dst)

def main():
    import pyarrow as pa
    import pyarrow.parquet as pq
    ap=argparse.ArgumentParser();ap.add_argument('data',type=Path);ap.add_argument('dest',type=Path);args=ap.parse_args()
    data,dest=args.data,args.dest
    releases=data/'releases/robotwin50-expert-visual-v0.1.1'
    toc=read(releases/'manifest.json');verified=read(releases/'verification.json')
    assert toc['reviewed']==verified['reviewed']==2500 and not verified['pending']
    cfg={x['name']:x for x in read(data/'source_manifest.json')['sources']}
    expert_zip=releases/'robotwin50-expert-visual-v0.1.1.zip'
    assert digest(expert_zip)==verified['bundle_sha256']
    link(expert_zip,dest/'expert'/expert_zip.name)
    link(releases/'verification.json',dest/'expert/verification.json')
    for task in toc['tasks']:
        src=Path(cfg[task['task']]['native_archive'])
        assert src.stat().st_size==task['native_bytes'] and digest(src)==task['native_sha256']
        link(src,dest/'expert/cameras'/(task['task']+'.zip'))
    cols=['observation.images.cam_high','observation.images.cam_left_wrist','observation.images.cam_right_wrist','observation.state','action','frame_index','timestamp']
    out=[]; awaiting_training_rows=0
    sample_root=data/'collected-random-review-1206'
    for done in sorted(sample_root.glob('*/finished.json')):
        r=read(done);root=done.parent
        if r['status'] not in ('natural_success','recovered'):
            continue
        if r.get('labels_only'):
            awaiting_training_rows+=1
            continue
        verified_case=read(root/'target-review-1205'/r['task']/'episode_000000.json')
        assert verified_case['status']=='reviewed'
        episode=read(root/'selected.json')['episodes'][0];assert episode['status']==r['status']
        rel=Path('collected')/r['status']/r['task']/str(r['seed']);dst=dest/rel;dst.mkdir(parents=True,exist_ok=True)
        config=read(root/'source_manifest.json')['sources'][0]
        rawh=Path(config['canonical_root'])/'data/chunk-000/episode_000000.parquet'
        labels=root/r.get('joint_directory','joint')/'labels/episode_000000.jsonl'
        if 'label_sha256' in r and digest(root/'annotations'/r['task']/'episode_000000.json')!=r['label_sha256']:
            raise ValueError('Rebuild this collected trajectory from its reviewed label.')
        raw_labels=labels.read_bytes()
        if any(v in raw_labels for v in (b'/home/',b'/data/',b'/data2/',b'Bearer ',b'C:\\Users')):raise ValueError('private path in frame metadata')
        rows=[json.loads(line) for line in raw_labels.splitlines()]
        table=pq.read_table(rawh,columns=cols)
        assert len(table)==len(rows)==r['frames'] and all(x['frame_index']==i for i,x in enumerate(rows))
        for cam in cols[:3]:
            # Keep embedded RGB bytes. External paths and local metadata are unnecessary in the public dataset.
            parts=[]
            for chunk in table[cam].chunks:
                b=chunk.field('bytes');assert b.null_count==0
                parts.append(pa.StructArray.from_arrays([b,pa.nulls(len(b),type=pa.string())],names=['bytes','path']))
            table=table.set_column(table.schema.get_field_index(cam),cam,pa.chunked_array(parts))
        target=dst/'trajectory.parquet';tmp=target.with_suffix('.pending')
        if not target.is_file():
            pq.write_table(table.replace_schema_metadata(None),tmp,compression='zstd');tmp.replace(target)
        saved=pq.ParquetFile(target);assert saved.metadata.num_rows==len(rows)
        for col in cols:
            if not saved.read(columns=[col])[col].equals(table[col]):raise ValueError(f'{rel} {col}')
        metadata=dst/'frames.jsonl'
        if metadata.exists() and digest(metadata)!=digest(labels):
            staged=metadata.with_suffix('.jsonl.pending')
            link(labels,staged)
            staged.replace(metadata)
        else:
            link(labels,metadata)
        row={k:r[k] for k in ('task','seed','status','frames')}
        if r['status']=='recovered':
            prefix=Path(episode['recovery_run'])/'native_steps/prefix_replay/steps.jsonl'
            row['prefix_frames']=sum(1 for _ in prefix.open()) if prefix.exists() else 0
            row['repair_frames']=len(rows)-row['prefix_frames']
        out.append(dict(**row,path=rel.as_posix(),trajectory_bytes=target.stat().st_size))
    files=list(sorted((dest/'expert').rglob('*')))
    files.extend(dest/row['path']/file for row in out for file in ('trajectory.parquet','frames.jsonl'))
    inventory=[{'path':f.relative_to(dest).as_posix(),'bytes':f.stat().st_size} for f in files if f.is_file()]
    result=dict(expert_episodes=toc['reviewed'],expert_frames=toc['reviewed_frames'],expert_tasks=len(toc['tasks']),
                collected=out,awaiting_training_rows=awaiting_training_rows,files=inventory)
    (dest/'index.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    doc=Path(__file__).with_name('MODELSCOPE_DATASET_CARD.md')
    shutil.copyfile(doc,dest/'README.md')
    print(json.dumps(dict(experts=result['expert_episodes'],collected=len(out),frames=sum(x['frames'] for x in out),by_outcome={s:sum(r['trajectory_bytes'] for r in out if r['status']==s) for s in ('natural_success','recovered')},bytes=sum(f['bytes'] for f in inventory),files=len(inventory)+2)))

if __name__=='__main__':main()
