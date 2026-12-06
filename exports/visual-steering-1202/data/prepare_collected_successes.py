"""Convert actual successful policy/teacher segments to the same canonical annotation pipeline."""
import argparse,copy,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from build_visual_pair import prepare_source,ImageStats,encoded_png,numeric_stats,write_json,write_jsonl
from robotwin50_pipeline import emit_request
from robotwin50_native import load_native
from recovery_execution import recorded_execution_evidence,terminal_attempt

def prepare(collection,expert_manifest,output):
    gathered=json.loads(collection.read_text());assert gathered['complete']
    expert=json.loads(expert_manifest.read_text());templates={s['name']:s for s in expert['sources']}
    by_task=defaultdict(list)
    for episode in gathered['episodes']:
        if collection.name=='COLLECTION_COMPLETE.json' and episode['status']=='natural_failure':
            # A matched recheck can rescue a seed after its original worker has returned.
            retained=collection.parent/episode['task']/f"seed-{episode['seed']}"/'done.json'
            if retained.is_file():
                candidate=json.loads(retained.read_bytes())
                if (candidate['status']=='recovered' and candidate['task']==episode['task']
                        and candidate['seed']==episode['seed']):
                    episode=candidate
        if episode.get('status') not in ('natural_success','recovered'):
            continue
        for segment in episode.get('training_segments',[]):by_task[episode['task']].append(segment)
    sources=[];lineage=[]
    for task,segments in sorted(by_task.items()):
        cfg=copy.deepcopy(templates[task]);template=prepare_source(cfg);info=copy.deepcopy(template['info'])
        first=template['episodes'][0]['episode_index']
        schema=pq.read_schema(template['root']/info['data_path'].format(episode_chunk=first//info['chunks_size'],episode_index=first))
        root=output/'canonical'/task;native_root=root/'native';native_root.mkdir(parents=True,exist_ok=True)
        cfg.update(canonical_root=str(root),native_format='recorded_npz',native_root=str(native_root))
        tasks={};episode_meta=[];stats_meta=[];global_index=0
        for number,segment in enumerate(segments):
            run=Path(segment['run']);phases=segment.get('phases',[segment.get('phase')]);phase='+'.join(phases)
            records=[]
            for name in phases:
                records_dir=run/'native_steps'/name
                if not (records_dir/'steps.jsonl').exists():continue
                for line in (records_dir/'steps.jsonl').read_text().splitlines():
                    record=json.loads(line);record['array_path']=str(records_dir/record['arrays']);records.append(record)
            assert records and records[-1]['episode_status'].get('eval_success') is True
            assert all(r['phase'] in phases and r['action_type']=='qpos' for r in records)
            records,discarded=terminal_attempt(records)
            if 'teacher' in phases:
                assert any(r['phase']=='teacher' for r in records), f'No executed correction in {run}'
            columns={name:[] for name in schema.names};native=defaultdict(list)
            image_stats={cam:ImageStats() for cam in ('cam_high','cam_left_wrist','cam_right_wrist')}
            prompts=[]
            for frame,record in enumerate(records):
                with np.load(record['array_path'],allow_pickle=False) as arrays:
                    if frame==0:
                        head_h,head_w=arrays['head'].shape[:2]
                    goal=record.get('original_instruction',record['instruction']).removeprefix('Task goal: ').split('\nCurrent instruction:')[0]
                    prompts.append(goal)
                    if goal not in tasks:tasks[goal]=len(tasks)
                    for field,value in dict(timestamp=frame/info['fps'],frame_index=frame,episode_index=number,
                                            index=global_index+frame,task_index=tasks[goal]).items():columns[field].append(value)
                    columns['observation.state'].append(arrays['qpos_target14'].tolist())
                    columns['action'].append(arrays['action14'].tolist())
                    native['scene_points_json'].append(arrays['scene_points_json'].tobytes().decode() if 'scene_points_json' in arrays else '{}')
                    for cam,key in [('cam_high','head'),('cam_left_wrist','left_wrist'),('cam_right_wrist','right_wrist')]:
                        field='observation.images.'+cam;_,height,width=info['features'][field]['shape']
                        rgb=np.asarray(Image.fromarray(arrays[key]).resize((width,height),Image.Resampling.BILINEAR))
                        columns[field].append(encoded_png(rgb));image_stats[cam].add(rgb)
                        if key=='head':
                            intrinsic=arrays['head_intrinsic_cv'].copy()
                            intrinsic[0]*=width/arrays[key].shape[1];intrinsic[1]*=height/arrays[key].shape[0]
                            native['intrinsic'].append(intrinsic);native['extrinsic'].append(arrays['head_extrinsic_cv'])
                    for arm in ('left','right'):
                        native[f'{arm}_gripper'].append(float(arrays[f'{arm}_gripper']))
                        native[f'{arm}_tcp'].append(arrays[f'{arm}_tcp_pose'].copy())
                        if frame==len(records)-1:
                            native[f'{arm}_gripper'].append(float(arrays[f'after_{arm}_gripper']))
                            native[f'{arm}_tcp'].append(arrays[f'after_{arm}_tcp_pose'].copy())
            table=pa.Table.from_arrays([pa.array(columns[f.name],type=f.type) for f in schema],schema=schema)
            parquet=root/f'data/chunk-000/episode_{number:06d}.parquet';parquet.parent.mkdir(parents=True,exist_ok=True)
            pq.write_table(table,parquet)
            state=np.asarray(table['observation.state'].to_pylist(),np.float32);action=np.asarray(table['action'].to_pylist(),np.float32)
            np.savez_compressed(native_root/f'episode_{number:06d}.npz',state=state,action=action,**{k:np.asarray(v) for k,v in native.items()})
            stats={'observation.images.'+k:v.result() for k,v in image_stats.items()}
            for key in schema.names:
                if not key.startswith('observation.images.'):stats[key]=numeric_stats(np.asarray(table[key].to_pylist()))
            episode_meta.append(dict(episode_index=number,length=len(records),tasks=list(dict.fromkeys(prompts))))
            stats_meta.append(dict(episode_index=number,stats=stats));global_index+=len(records)
            aligned=load_native(cfg,number,state,action)
            emit_request(output/'requests',cfg,number,parquet,table,aligned,prompts)
            request_path=output/'requests'/task/f'episode_{number:06d}.json';request=json.loads(request_path.read_text())
            request['execution_context']=dict(source_run=str(run),phase=phase,successful=True,policy_head_wh=[int(head_w),int(head_h)],
                instructions=list(dict.fromkeys(r['instruction'] for r in records)),
                executed_program=(run/'teacher_program.executed.py').read_text() if 'teacher' in phases else None,
                **recorded_execution_evidence(run,records))
            if discarded:request['execution_context']['superseded_policy_rows']=discarded
            write_json(request_path,request);lineage.append(dict(task=task,episode_index=number,**request['execution_context']))
        info.update(total_episodes=len(episode_meta),total_frames=global_index,total_tasks=len(tasks),total_videos=0,
                    total_chunks=1,chunks_size=1000,splits={'train':f'0:{len(episode_meta)}'},
                    data_path='data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet')
        write_json(root/'meta/info.json',info);write_jsonl(root/'meta/episodes.jsonl',episode_meta)
        write_jsonl(root/'meta/episodes_stats.jsonl',stats_meta)
        write_jsonl(root/'meta/tasks.jsonl',[dict(task_index=i,task=t) for t,i in tasks.items()])
        sources.append(cfg)
    result=dict(complete=False,expected_tasks=sorted(by_task),sources=sources,
                collection=str(collection),lineage=lineage,source_type='actual_successful_policy_and_teacher_segments')
    write_json(output/'source_manifest.json',result)
    return dict(tasks=len(sources),episodes=len(lineage),output=str(output))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--collection',type=Path,required=True)
    p.add_argument('--expert-manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(prepare(a.collection,a.expert_manifest,a.output)))
