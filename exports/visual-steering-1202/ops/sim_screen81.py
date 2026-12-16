"""Fixed-width, paired drawer checkpoint comparison. The 192-episode archive is never modified.

Only a single guide can differ. A candidate score is assembled in a separate report.
Reference and candidate need identical scheduler, task, other tables and B16 protocol.
The full candidate archive is opened only for the independent equivalence audit.
"""
import sys, time, json, os, hashlib
from pathlib import Path
from sim_live79 import run as execute, JOBS, EVALUATION, B, q, BANK
from functools import lru_cache
from sim_reuse79 import trace as fingerprint

fingerprint=lru_cache(maxsize=5000)(fingerprint)


PANEL=q.read(B/'public'/(BANK[1:]+'.json'))
SEEDS=PANEL['seeds']


def location(tag):
    assert tag.startswith(('fixed73-','cabinet-placement75-','cabinet-retry75-','cabinet-prevent75-')) and Path(tag).name==tag
    label=tag if tag.startswith('cabinet-')else'cabinet-'+tag
    return EVALUATION/(label+BANK)/'formal/A'


def signature(tag,which,bank=None):
    bank=JOBS/tag if bank is None else bank
    t=q.read(bank/'size_slots.json')
    assert t['scheduler'] in ('cabinet-recenter-v1','cabinet-regrasp-v1','cabinet-placement75','cabinet-prevent75')
    removed=t['tables'].pop(which)
    assert removed['table']=='guide' and which in ('regrasp','recenter','prevent')
    def h(entry):
        path=(bank/entry['checkpoint']/'size_prompt.pt').resolve()
        return hashlib.sha256(path.read_bytes()).hexdigest()
    return t,{k:h(e)for k,e in t['tables'].items()},h(removed)


def trace(path,route):
    result=q.read(path/'result.json')
    seed=result['seed']
    cohort=PANEL['by_seed'][str(seed)]
    assert result['language_protocol']==PANEL['sha256'] and result['goal']==cohort['text']
    assert result['condition']=='A'
    steps=[json.loads(l)for l in (path/'chunks.jsonl').read_bytes().splitlines()]
    assert steps[-1]['end']==result['steps']
    j=0;start=None;requests=[]
    for i,c in enumerate(steps,1):
        k=f'put_object_cabinet:{seed}:{i}'.encode()
        noise=int.from_bytes(hashlib.sha256(k).digest()[:8],'big')%(2**63-1)
        assert c['start']==j and c['instruction']==cohort['text'] and c['noise_seed']==noise
        if route in c['route'] and start is None:start=j
        requests.append((seed,noise,tuple(c['route'])))
        j=c['end']
    return bool(result['native_success']),start,requests


def batch_members(logs):
    return {(r['seed'],r['noise_seed'],tuple(r['prompt_route']))for p in logs
            for l in p.read_bytes().splitlines()for r in json.loads(l)['requests']
            if r['numerical_width']==16}


def plan(base,candidate,which,bank=None):
    clock=time.perf_counter()
    a,b,u=signature(base,which)
    x,y,v=signature(candidate,which,bank)
    assert a==x and b==y and u!=v
    d=location(base)
    available=batch_members(d.glob('batches-g*.jsonl'))
    active,carry,wins={},{},[]
    prefix=0
    for seed in SEEDS:
        p=d/f'seed-{seed}'
        init=q.read(p/'initial.json')
        assert Path(init['checkpoint']).resolve()==(JOBS/base).resolve()
        assert init['task']=='put_object_cabinet' and init['slot_scheduler']==a['scheduler']
        assert (init['horizon'],init['denoising_steps'],init['limit'])==(50,10,700)
        win,first,requests=trace(p,which)
        assert all(k in available for k in requests)
        if first is not None:
            active[seed]=first
        else:
            carry[seed]=win
            prefix+=len(requests)
        if win:wins.append(seed)
    assert len(carry)+len(active)==len(SEEDS)==192
    return dict(base=base,target=candidate,route=which,scheduler=a['scheduler'],active=active,carry=carry,
                win_ref=wins,cached_calls=prefix,check_s=time.perf_counter()-clock,
                ref_table=u,target_table=v,fixed_tables=b)


def audit(row,actual,logs,full,compare=True):
    shifted={}
    votes=dict(row['carry'])
    calls=0
    for seed,cut in row['active'].items():
        p=actual/f'seed-{seed}'
        win,first,requests=trace(p,row['route'])
        assert all(k in logs for k in requests)
        if first!=cut:shifted[seed]=[cut,first]
        votes[seed]=win
        calls+=len(requests)
    assert sorted(votes)==sorted(SEEDS)
    out=dict(ref=row['base'],target=row['target'],route=row['route'],active=row['active'],n=len(votes),
             cut_difference=shifted,cached=len(row['carry']),cached_calls=row['cached_calls'],wins=sum(votes.values()),affected_calls=calls,
             reference_wins=len(row['win_ref']),identity_check_s=row['check_s'],
             fixed_tables=row['fixed_tables'],ref_table=row['ref_table'],target_table=row['target_table'])
    if compare:
        # The held-out run is not used when selecting the subset or generating its outputs.
        control={s:q.read(full/f'seed-{s}/result.json')['native_success'] for s in SEEDS}
        out['different_winners']=sorted(s for s in SEEDS if votes[s]!=control[s])
        out['prefix_changed']=[]
        out['episode_changed']=[]
        for s in SEEDS:
            left=actual if s in row['active']else location(row['base'])
            right=full
            if left!=right and fingerprint(left,s,'_whole_episode')['hash']!=fingerprint(right,s,'_whole_episode')['hash']:
                out['episode_changed'].append(s)
            if s in row['active']:
                origin=location(row['base'])
                if fingerprint(left,s,row['route'])['hash']!=fingerprint(origin,s,row['route'])['hash']:
                    out['prefix_changed'].append(s)
    out["accepted"]=bool(compare and not shifted and not out["episode_changed"] and not out["different_winners"] and not out["prefix_changed"])
    return out


def historical(dest):
    dest.mkdir()
    results=[]
    reject=False
    try:plan('fixed73-recenter-44500','cabinet-placement75-route-only-44500','recenter')
    except AssertionError:reject=True
    assert reject
    for route,control in [('recenter',44500),('regrasp',46500)]:
        base=f'fixed73-{route}-{control}'
        for path in sorted(JOBS.glob(f'fixed73-{route}-*')):
            if path.name==base:continue
            method=plan(base,path.name,route)
            full=location(path.name)
            logs=batch_members(full.glob('batches-g*.jsonl'))
            out=audit(method,full,logs,full)
            results.append(out)
            q.save(dest/'results.json',results)
            print(path.name,out['wins'],out['different_winners'],out['episode_changed'],flush=True)


def live(dest,card,backend,base,candidate,which):
    method=plan(base,candidate,which)
    seeds=list(method['active'])
    execute(dest,card,backend,candidate,seeds)
    label=location(candidate).parents[1].name
    run=dest/label/'formal/A'
    direct=q.read(dest/'live.json')
    out=audit(method,run,batch_members([dest/'batches.jsonl']),location(candidate))
    out['with_policy_and_selection_s']=direct['total_s']+out['identity_check_s']
    out['fresh_rollouts']=len(seeds)
    out['same_states_and_routes']=sum(r['same_states']and r['same_chunks']for r in direct['paired'])
    q.save(dest/'screen.json',out)
    print('paired',out['wins'],out['different_winners'],out['episode_changed'],flush=True)


if __name__=='__main__':
    root=Path(sys.argv[1])
    if len(sys.argv)==2:historical(root)
    else:live(root,int(sys.argv[2]),*sys.argv[3:])
