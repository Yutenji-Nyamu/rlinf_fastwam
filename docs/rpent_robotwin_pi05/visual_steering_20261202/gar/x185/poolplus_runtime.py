"""Read-only audit of actual X186 training batches, teacher remap and an existing checkpoint.

Run with CUDA_VISIBLE_DEVICES='' in the independent xplus186 source directory.
Stdout is a self-contained receipt. Never generates a scheduling marker.
"""
import ast
import json
import os
import re
import sys
import numpy as np
from poolplus186 import BASE,L,E,dirs,read,sha
from poolplus_variant import KEY,OLD_KEY,reference


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    import torch
    from safetensors import safe_open
    home,store=dirs('full')
    x=home/'x186'
    q=x/'run'
    gate=read(x/'ready_poolplus.json')
    trial=read(BASE/'plus_forecast.json')
    for name,digest in gate['hashes'].items():
        assert sha(x/name)==digest
    for name in ('draws','actions_sha256','semantic_sha256','proprio_sha256','added_draws','shared','build'):
        assert gate[name]==trial['expected_draws' if name=='draws' else name]
    assert gate['passed'] and gate['new_action_source']=='issued'
    assert gate['checked_issued_pairs']==124 and gate['checked_labels']==372
    records=read(home/'admitted.json')
    assert all(v['key']!=OLD_KEY for v in records)
    target=gate['replacement']
    shard=target['teacher']
    a=store.parent/'by_key'/(KEY+'.safetensors')
    b=store/'delta'/f"keys-{shard['first']:09d}-{shard['stop']:09d}.safetensors"
    raw=read(BASE/'poolplus_smooth_teacher.json')
    assert sha(a)==raw['sha256'] and sha(b)==shard['sha256']
    with safe_open(str(a),framework='pt') as f,safe_open(str(b),framework='pt') as g:
        for t in ('feature','frame'):
            assert torch.equal(f.get_tensor(t),g.get_tensor(t))
        assert g.get_tensor('frame').tolist()==list(range(30,264))
        assert g.get_tensor('key').tolist()==list(range(shard['first'],shard['stop']))
    draw=np.load(x/'draws.npy',mmap_mode='r').reshape(-1,256)
    lookup=np.load(x/'lookup.npy',mmap_mode='r')
    hit=np.flatnonzero(draw.ravel()>=L)
    ids=draw.ravel()[hit]
    episodes=lookup[ids,0]-E
    _,first=np.unique(episodes,return_index=True)
    assert len(first)==len(records)==124 and len(hit)==gate['added_draws']
    assert np.bincount(episodes).tolist()==[v['draws']for v in records]
    def seen(i):
        n=int(np.searchsorted(hit,i*256))
        return dict(updates=i,draws=n,distinct_starts=len(np.unique(ids[:n])),
                    distinct_trajectories=len(np.unique(episodes[:n])),
                    smooth=int(np.sum(episodes[:n]==index)))
    index,=[j for j,v in enumerate(records)if v['key']==KEY]
    item=records[index]
    k=int(first[index])
    position=int(hit[k])
    first_sample=dict(update=position//256+1,rank=position%2,draw_id=int(ids[k]),
                      frame=int(lookup[ids[k],1]),physical=int(lookup[ids[k],3]))
    assert first_sample['physical']==item['physical']+first_sample['frame']-item['cut']
    assert reference(KEY)['encoded']==target['encoded_sha256']
    if '--exposures' in sys.argv:
        import csv
        writer=csv.writer(sys.stdout,lineterminator='\n')
        writer.writerow(('task','seed','key','cut','length','eligible_starts','first_update','through_250',
                         'draws_30000','unique_starts_30000','source','encoded_sha256'))
        through=np.bincount(episodes[hit<250*256],minlength=len(records))
        unique=np.bincount(lookup[np.unique(ids),0]-E,minlength=len(records))
        assert np.all(through<=[row['draws']for row in records])
        assert np.all(unique<=[row['starts']for row in records])
        for j,row in enumerate(records):
            writer.writerow((row['t'],row['seed'],row['key'],row['cut'],row['n'],row['starts'],
                             hit[first[j]]//256+1,through[j],row['draws'],unique[j],
                             gate['new_action_source'],reference(row['key'])['encoded']))
        return
    observed={}
    for f in sorted(x.glob('train*.log')):
        for line in f.read_text().splitlines():
            for match in re.findall(r'poolplus186 verified recovery (\{[^{}]*\})',line):
                row=ast.literal_eval(match)
                if row['step']!=1:continue
                rank=row['rank']
                expected=draw[0,rank::2]
                expected=expected[expected>=L]
                assert row['step']==1 and expected.tolist()==row['draw_ids']
                assert lookup[expected,3].tolist()==row['physical']
                assert lookup[expected,1].tolist()==row['frames']
                observed[rank]=row
    assert set(observed)=={0,1}
    pref=[]
    for rank in range(2):
        doc=read(x/f'prefix-probe-{rank}.json')
        train=read(x/f'prefix-train-{rank}.json')
        assert doc['passed'] and doc['token']['draws']==gate['draws'] and train['token']==doc['token']
        assert train['reused']==gate['shared'] and train['built']==gate['build']
        pref.append(dict(rank=rank,checked=doc['checked'],mismatched=doc['mismatched'],
                         reused=train['reused'],built=train['built'],seconds=train['seconds']))
    latest=read(q/'latest.json')
    step=latest['step']
    assert latest['draws']==gate['draws'] and latest['pool']=='poolplus186' and step>=250
    file=q/f'step-{step:06d}.pt'
    assert file.stat().st_size==latest['step_bytes']
    assert (q/f'optimizer-{step:06d}.pt').stat().st_size==latest['optimizer_bytes']
    state=torch.load(file,map_location='meta',weights_only=True,mmap=True)
    assert all(state[k]==latest[k] for k in ('step','draws','pool'))
    assert state['model'] and state['space186'] and state['window']==160
    opt=torch.load(q/f'optimizer-{step:06d}.pt',map_location='meta',weights_only=True,mmap=True)
    assert opt['state'] and opt['param_groups']
    rows=[json.loads(line)for line in(q/'train.jsonl').read_text().splitlines() if line.endswith('}')]
    assert step in {v['step']for v in rows}
    evidence=[]
    for v in rows:
        i=v['step']
        if i>step:continue
        assert v['added_through']==int(np.searchsorted(hit,256*i))
        assert v['global_batch']==256 and v['pool']==latest['pool']
        if i in (25,250,step):
            evidence.append(dict(seen(i),logged_added=v['added_through'],action=v['action']))
    report=dict(pool=latest['pool'],draws_sha256=latest['draws'],verified_inputs=sorted(gate['hashes']),
                duplicated_teacher_values_equal=True,source_sha256=raw['sha256'],
                remapped_sha256=shard['sha256'],smooth_first=first_sample,
                prefixes=pref,first_batch=[observed[j]for j in (0,1)],through_checkpoint=evidence,
                checkpoint=dict(step=step,model_bytes=latest['step_bytes'],optimizer_bytes=latest['optimizer_bytes'],
                                model_tensors=len(state['model']),spatial_tensors=len(state['space186']),
                                optimizer_state_count=len(opt['state']),tag_and_draws_verified=True),
                plan_full=seen(len(draw)),plan_first_all_trajectories_update=int(hit[first.max()]//256+1))
    print(json.dumps(report,sort_keys=True,indent=2))


if __name__=='__main__':
    main()
