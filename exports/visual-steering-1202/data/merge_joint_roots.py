"""Append the newly labeled successful rollouts to the expert joint, retaining one SFT dataset."""
import argparse,copy,json,os,shutil
from collections import Counter
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from build_visual_pair import read_jsonl,write_json,write_jsonl,replace_column,numeric_stats

def merge(expert,extra,output,collection,sample=False):
    marker='SAMPLE_COMPLETE.json' if sample else 'BUILD_COMPLETE.json'
    base_receipt=json.loads((expert/marker).read_text())
    if not sample:assert base_receipt['ready_for_formal_training'] and len(base_receipt['tasks'])==50
    assert json.loads(collection.read_text())['complete']
    roots=[expert]
    if extra is not None:
        assert json.loads((extra/'SAMPLE_COMPLETE.json').read_text())['language_complete'];roots.append(extra)
    if (output/marker).exists():return json.loads((output/marker).read_text())
    output.mkdir(parents=True,exist_ok=True)
    info=copy.deepcopy(json.loads((expert/'meta/info.json').read_text()))
    tasks={};episodes=[];stats=[];origins=[];frames=0
    for root_index,root in enumerate(roots):
        source_info=json.loads((root/'meta/info.json').read_text())
        assert all(source_info[k]==info[k] for k in ('fps','features','robot_type'))
        source_tasks={r['task_index']:r['task'] for r in read_jsonl(root/'meta/tasks.jsonl')}
        mapping={}
        for old_id,text in source_tasks.items():
            if text not in tasks:tasks[text]=len(tasks)
            mapping[old_id]=tasks[text]
        source_stats={r['episode_index']:r['stats'] for r in read_jsonl(root/'meta/episodes_stats.jsonl')}
        source_origins={r['episode_index']:r for r in read_jsonl(root/'episodes_manifest.jsonl')}
        for episode in read_jsonl(root/'meta/episodes.jsonl'):
            old=episode['episode_index'];new=len(episodes);length=episode['length']
            src=root/source_info['data_path'].format(episode_chunk=old//source_info['chunks_size'],episode_index=old)
            dest=output/f'data/chunk-{new//1000:03d}/episode_{new:06d}.parquet';dest.parent.mkdir(parents=True,exist_ok=True)
            stat=copy.deepcopy(source_stats[old])
            if root_index==0:
                assert old==new and all(k==v for k,v in mapping.items())
                if not dest.exists():os.link(src,dest)
            else:
                table=pq.read_table(src)
                replacements={'episode_index':[new]*length,'index':range(frames,frames+length),
                              'task_index':[mapping[x] for x in table['task_index'].to_pylist()]}
                for key,values in replacements.items():
                    table=replace_column(table,key,values);stat[key]=numeric_stats(np.asarray(list(values)))
                pq.write_table(table,dest)
            for folder,suffix in [('labels','.jsonl'),('annotations','.json'),('geometry','.npz')]:
                source_file=root/folder/f'episode_{old:06d}{suffix}'
                target_file=output/folder/f'episode_{new:06d}{suffix}';target_file.parent.mkdir(exist_ok=True)
                if source_file.exists() and not target_file.exists():os.link(source_file,target_file)
            episodes.append({**episode,'episode_index':new});stats.append(dict(episode_index=new,stats=stat))
            origins.append({**source_origins[old],'episode_index':new,'labeled_source_root':str(root)})
            frames+=length
    info.update(total_episodes=len(episodes),total_frames=frames,total_tasks=len(tasks),total_chunks=(len(episodes)+999)//1000,
                chunks_size=1000,splits={'train':f'0:{len(episodes)}'},data_path='data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet')
    write_json(output/'meta/info.json',info);write_jsonl(output/'meta/tasks.jsonl',[dict(task_index=i,task=t) for t,i in tasks.items()])
    write_jsonl(output/'meta/episodes.jsonl',episodes);write_jsonl(output/'meta/episodes_stats.jsonl',stats)
    write_jsonl(output/'episodes_manifest.jsonl',origins)
    result=dict(format='robotwin50-joint-visual-language-v1',ready_for_formal_training=not sample,episodes=len(episodes),frames=frames,
                tasks=dict(Counter(r['source'] for r in origins)),
                expert_episodes=base_receipt['episodes'],collected_success_episodes=len(episodes)-base_receipt['episodes'],
                roots=[str(r) for r in roots],collection=str(collection),guidance_schema='gr00t2-points-v1',
                normalization='unchanged_Sidney_mean_std',language_complete=True)
    write_json(output/marker,result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--expert',type=Path,required=True);p.add_argument('--extra',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--collection',type=Path,required=True)
    p.add_argument('--sample',action='store_true',help='Merge real small samples without writing a formal completion marker')
    a=p.parse_args();print(json.dumps(merge(a.expert,a.extra,a.output,a.collection,a.sample)))
