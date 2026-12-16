"""Prospective fixed-B16 drawer screening, with a separate full-run audit.

For an unchanged scheduler, before a guide is first selected no state depends
on that guide. Score the complement from the reference, never from the target.
Every affected seed starts at step 0 and performs ordinary policy inference.
"""
from pathlib import Path
import sys,json,time
from sim_live79 import JOBS,BANK,ROOT,q,run
from sim_screen81 import location,plan,trace,batch_members,fingerprint,SEEDS,signature

KEYS={'placement75':'recenter','retry75':'regrasp','prevent75':'prevent'}
BASE='cabinet-placement75-route-only-44500'


def proposal(output,base,phase,role,step):
    assert phase in KEYS and role in ('final','best','early') and step>0
    assert ROOT in output.resolve().parents
    key=KEYS[phase]
    scheduler={'placement75':'cabinet-placement75','retry75':'cabinet-regrasp-v1',
               'prevent75':'cabinet-prevent75'}[phase]
    cfg=q.read(JOBS/base/'size_slots.json')
    assert cfg['scheduler']==scheduler and cfg['tables'][key]['table']=='guide'
    checkpoint=JOBS/f'slot2-{phase}-256-adamw/checkpoints/global_step_{step}'
    assert q.read(checkpoint/'size_complete.json')['step']==step
    cfg['tables'][key]=dict(checkpoint=str(checkpoint),table='guide')
    tag=f'cabinet-{phase}-{role}-{step}'
    model=output/tag
    q.save(model/'size_slots.json',cfg)
    return plan(base,tag,key,model),model


def one(folder,card,base=BASE,phase='placement75',role='final',step=25000,dry=False):
    start=time.monotonic()
    assert card in (5,6)
    folder.mkdir()
    row,bank=proposal(folder,base,phase,role,step)
    seeds=list(row['active'])[card-5::2]
    assert len(seeds)<=48
    route=row['route']
    if dry:
        print('selection',card,seeds,route,len(row['carry']),row['target_table'][:12],flush=True)
        return
    here=folder/'live'
    changes={}
    if seeds:
        run(here,card,'native',row['target'],seeds,bank=bank)
        actual=here/(row['target']+BANK)/'formal/A'
        members=batch_members([here/'batches.jsonl'])
        for seed in seeds:
            p=actual/f'seed-{seed}'
            assert Path(q.read(p/'initial.json')['checkpoint'])==bank
            win,first,requests=trace(p,route)
            assert first==row['active'][seed] and all(req in members for req in requests)
            key=fingerprint(actual,seed,route)['hash']
            assert key==fingerprint(location(base),seed,route)['hash'],('different prefix',seed)
            changes[seed]=dict(start=first,success=win,calls=len(requests),prefix=key,
                                full=fingerprint(actual,seed,'_whole_episode')['hash'])
    out=dict(card=card,base=base,target=row['target'],scheduler=row['scheduler'],route=route,
             old=row['ref_table'],new=row['target_table'],fixed=row['fixed_tables'],carry=row['carry'],
             active=row['active'],win_ref=row['win_ref'],updated=changes,seconds=time.monotonic()-start)
    q.save(folder/'fresh.json',out)
    print('fresh',card,'recomputed',len(seeds),'success',sum(v['success'] for v in changes.values()),flush=True)


def join(left,right,check=False):
    # The initial forecast is written *before* the independent formal evaluation.
    a,b=[q.read(t/'fresh.json')for t in (left,right)]
    assert {a['card'],b['card']}=={5,6}
    assert all(a[k]==b[k] for k in a if k not in ('updated','card','seconds'))
    assert a['updated'].keys().isdisjoint(b['updated'])
    changed={**a['updated'],**b['updated']}
    assert changed.keys()==a['active'].keys() and changed.keys().isdisjoint(a['carry'])
    votes={**a['carry'],**{k:v['success']for k,v in changed.items()}}
    assert sorted(map(int,votes))==sorted(SEEDS)
    wins={int(k)for k,v in votes.items()if v}
    ref=set(a['win_ref'])
    summary={k:a[k]for k in ('base','target','scheduler','route','old','new','fixed')}
    summary.update(active=sorted(map(int,changed)),fresh=len(changed),carried=len(a['carry']),score=len(wins),
                   before=len(ref),gained=sorted(wins-ref),lost=sorted(ref-wins),votes=votes,
                   seconds=max(a['seconds'],b['seconds']))
    pred=left/'prediction.json'
    if not check:
        assert not pred.exists()
        q.save(pred,summary)
    else:
        assert q.read(pred)==summary
        target=location(a['target'])
        assert signature(a['target'],a['route'])==signature(a['target'],a['route'],left/a['target'])
        flags=batch_members(target.glob('batches-g*.jsonl'))
        fields={'outcome':[],'trajectory':[]}
        for seed in SEEDS:
            k=str(seed)
            p=target/f'seed-{seed}'
            init=q.read(p/'initial.json')
            assert Path(init['checkpoint']).resolve()==(JOBS/a['target']).resolve()
            assert init['slot_scheduler']==a['scheduler']
            win,first,requests=trace(p,a['route'])
            assert all(req in flags for req in requests)
            if win!=votes[k]:fields['outcome'].append(seed)
            old=changed[k]['full'] if k in changed else fingerprint(location(a['base']),seed,'_whole_episode')['hash']
            if first!=a['active'].get(k) or old!=fingerprint(target,seed,'_whole_episode')['hash']:
                fields['trajectory'].append(seed)
        summary.update(differences=fields,equal=not any(fields.values()))
        q.save(left/'audit.json',summary)
    print({k:v for k,v in summary.items()if k not in ('votes','fixed','new','old')},flush=True)


if __name__=='__main__':
    mode=sys.argv[1]
    if mode in ('join','audit'):join(Path(sys.argv[2]),Path(sys.argv[3]),mode=='audit')
    elif mode=='dry':one(Path(sys.argv[2]),int(sys.argv[3]),step=int(sys.argv[4]),dry=True)
    elif mode=='predict':one(Path(sys.argv[2]),int(sys.argv[3]))
    else:raise ValueError(mode)
