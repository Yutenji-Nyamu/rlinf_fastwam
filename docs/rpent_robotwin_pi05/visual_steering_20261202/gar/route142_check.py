"""CPU-only end-to-end check of the separate split with the same OpenPI transforms and Mixed."""
from pathlib import Path
import os,sys,json
import numpy as np

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parents[3]
sys.path[:0]=[str(d) for d in (ROOT.parent/'train142',BASE/'training',BASE/'rlinf',
       BASE/'ops',BASE/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar')]


def run(partial=False):
    import torch
    import pyarrow.parquet as pq
    from mix141 import Mixed,transformed,records
    from openpi import transforms
    from openpi.shared import normalize
    from omegaconf import OmegaConf
    from pool140_index import window
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    jobs=Path(json.loads((ROOT.parent/'finished.json').read_bytes())['raw']).parents[2]
    if partial:
        import tempfile
        from route142_pack import convert,read,save,BASE as raw_path,CAM
        from build_visual_pair import write_jsonl
        work=tempfile.TemporaryDirectory(dir=ROOT)
        dest=Path(work.name)/'probe'
        (dest/'data/chunk-000').mkdir(parents=True)
        raw=Path(read(raw_path)['raw'][0]['root'])
        packed=[]
        rows=[]
        offset=0
        for item in read(ROOT/'route142_index.json')['rows']:
            if not (ROOT/'cameras'/(item['trace']+'.npz')).exists():continue
            i=len(rows)
            rec=convert((item,i,offset,dest,raw/'data/chunk-000/episode_000000.parquet'))
            packed.append(rec)
            rows.append(dict(root=str(dest),offset=offset,pool='recovery142',episode=i,
                             spans=[item['span']],events=item['targets']))
            offset+=item['span'][1]
        meta=dest/'meta'
        info=read(raw/'meta/info.json')
        info.update(total_episodes=len(rows),total_frames=offset,total_tasks=len(rows),splits={'train':f'0:{len(rows)}'})
        for col in CAM.values():info['features'][col]['shape']=[3,240,320]
        save(meta/'info.json',info)
        write_jsonl(meta/'episodes.jsonl',[dict(episode_index=i,tasks=[r['command']],length=r['stop']) for i,(r,_) in enumerate(packed)])
        write_jsonl(meta/'tasks.jsonl',[dict(task_index=i,task=r['command']) for i,(r,_) in enumerate(packed)])
        write_jsonl(meta/'episodes_stats.jsonl',[st for _,st in packed])
    else:
        rows=json.loads((ROOT/'teachers/route142_manifest.json').read_bytes())['rows']
    official,settings=records(jobs)
    assert len(official)==89
    norm=transforms.Normalize(normalize.load(Path(settings['norm_stats_path']).parent),use_quantiles=False)
    cfg=OmegaConf.load(max((jobs/'gar117-guided').glob('launches/*/resolved.yaml'))).actor.model
    datasets=transformed(rows,cfg)
    sample=Mixed(rows,datasets,42,0,1000)
    starts=checks=probes=duplicate=0
    def parquet(row):
        return Path(row['root'])/f"data/chunk-000/episode_{row['episode']:06d}.parquet"
    old_q=[]
    for r in official[50:]:
        (a,b),=r['spans']
        table=pq.read_table(parquet(r),columns=['observation.state','action'],use_threads=False)
        old_q.append(np.hstack([np.asarray(table[k].to_pylist(),dtype='f')[a:b] for k in ('observation.state','action')]))
    archived=np.concatenate(old_q)
    history={x.tobytes() for x in archived}
    for row in rows:
        table=pq.read_table(parquet(row),columns=['observation.state','action'],use_threads=False)
        y,state=(np.asarray(table[k].to_pylist(),dtype='f') for k in ('action','observation.state'))
        n=len(y)
        assert np.array_equal(state[1:],y[:-1])
        assert row['offset']==starts and row['spans']==[[0,n]]
        starts+=n
        duplicate+=sum(x.tobytes() in history for x in np.hstack([state,y]))
        actions=norm({'actions':y})['actions'].astype('f')
        start=np.arange(n)
        after=start[:,None]+np.arange(50)
        raw=np.pad(actions[np.minimum(after,n-1)],((0,0),(0,0),(0,18)))
        for a in sorted({0,n-1}):
            item=datasets[row['root']][row['offset']+a]
            size=min(50,n-a)
            assert np.array_equal(np.asarray(item['actions'],dtype='f')[:size],raw[a,:size])
            probes+=1
        raw[after>=n]=np.nan
        for k in range(5):
            x,m,v,g=sample.prepare(raw,start+row['offset'],0,0,budget=k)
            assert torch.isfinite(x).all() and torch.isfinite(g).all()
            for j in range(n):
                goal,mask,valid=window(dict(span=[0,n],targets=row['events']),actions,j,k)
                assert np.array_equal(mask,m[j].numpy()) and np.array_equal(valid,v[j].numpy())
                assert np.array_equal(goal,g[j].numpy())
                checks+=1
    assert checks==starts*5 and starts==sum(r['spans'][0][1] for r in rows)
    if not partial:assert checks==6225 and starts==1245 and probes==26
    result=dict(episodes=len(rows),starts=starts,all_budget_checks=checks,transformed_items=probes,
                duplicate_state_action_rows_vs_39=duplicate)
    (ROOT/('route142_partial.json' if partial else 'route142_check.json')).write_text(json.dumps(result))
    print(json.dumps(result))


if __name__=='__main__':run('--partial' in sys.argv)
