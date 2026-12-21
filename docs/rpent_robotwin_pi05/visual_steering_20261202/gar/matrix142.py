"""Three paired six-way comparisons plus one old-planner control at 50k."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def rows(p):
    return [json.loads(s) for s in p.read_bytes().splitlines()]


def audit_reactive(folder,bank,calls):
    counts=Counter()
    reasons=Counter()
    fallback=[]
    for seed in bank['seeds']:
        case=folder/f'seed-{seed}'
        for reaction,chunk in zip(rows(case/'reaction.jsonl'),rows(case/'chunks.jsonl'),strict=True):
            phase=reaction['outcome']
            assert chunk['gar']['channel']==5
            assert reaction['start']==chunk['start'] and reaction['noise']==chunk['noise_seed']
            if phase=='prefix':
                assert chunk['end']==reaction['stop'] or chunk['end']==json.loads((case/'result.json').read_bytes())['steps']
            if phase=='regenerated':
                assert (case/f"proposal-{reaction['start']:04d}.npy").is_file()
            if phase in ('prefix','autonomous'):
                assert not chunk['gar']['goals']
            counts[phase]+=1
            reasons[reaction['decision']['route']]+=1
            d=reaction['decision']
            if d['route']=='review':
                fallback.append(dict(seed=seed,start=chunk['start'],reason=d.get('reason','other')))
    assert sum(counts.values())==calls
    sent=sum(len(b['requests']) for f in folder.glob('batches-g*.jsonl') for b in rows(f))
    assert sent==calls+counts['regenerated'],(sent,calls,counts)
    return dict(outcomes=dict(counts),routes=dict(reasons),model_requests=sent,fallback=fallback,
                degraded=any(r['reason'] in ('preview_error','handoff drift') for r in fallback))


def run(args,a,group):
    if args.command=='plan':
        with TemporaryDirectory() as tmp:
            return matrix(Path(tmp),args.checkpoints,a,group,'plan')
    return matrix(args.output.resolve(),args.checkpoints,a,group,args.command)


def matrix(out,checkpoints,a,group,cmd):
    q=a.q
    specs=a.grid(checkpoints,out)
    _,bank=q.cohort('formal',specs[0]['label'])
    assert len(bank['seeds'])==192 and q.CARDS==(5,6) and bank['task']==a.TASK
    fixed=[]
    extras=[]
    runtime=[]
    out.mkdir(exist_ok=True,parents=True)
    for i,model in enumerate(checkpoints):
        part=specs[5*i:5*i+5]
        assert [p['budget'] for p in part]==list(range(5))
        part.append(dict(a.candidate(model,out,'reactive'),budget=4,channel=5))
        order=[0,5,1,2,3,4]
        if i==0:
            part.append(dict(a.candidate(model,out,'legacy-planner'),budget=4,channel=6))
            order.append(6)
        root=out/('runtime-'+str(part[0]['step']))
        runtime.append((root,model,part,order))
    all_specs=[s for _,_,part,_ in runtime for s in part]
    assert len({s['label'] for s in all_specs})==19
    if cmd=='check':
        assert group.load(out/'candidates-all.json')==all_specs
    else:
        if (out/'candidates-all.json').exists():
            raise FileExistsError('Use a new directory or check existing results')
        group.save(out/'candidates.json',specs)
        group.save(out/'candidates-all.json',all_specs)
    for root,model,part,order in runtime:
        if cmd!='check':
            cfg=group.plan(root,model,bank['seeds'],order,1,None,part)
            assert [e['budget'] for e in cfg['entries']]==order
            assert [len(l) for l in cfg['lanes']]==[24]*8
            if cmd=='plan':
                continue
            group.execute(root,cfg,str(q.OPS))
        for ch,s in enumerate(part):
            folder=out/'rollouts'/s['label']/'formal/A'
            report={**s,**group.load(folder/'verified.json')}
            if cmd=='check':
                assert group.load(out/(s['label']+'.json'))==report
                verify=a.audit(folder,bank,report)
                indicators=a.audit_guidance(folder,bank,ch,verify['calls'])
                assert all(report[k]==v for k,v in {**verify,**indicators}.items())
            else:
                group.save(out/(s['label']+'.json'),report)
            assert report['n']==192
            for seed in bank['seeds']:
                episode=folder/f'seed-{seed}'
                assert (episode/'review142.mp4').stat().st_size>0 and (episode/'review142.json').is_file()
            (fixed if ch<5 else extras).append(report)
            print(s['step'],s['mode'],report['success'],report['calls'],flush=True)
    if cmd=='plan':
        print('PLAN142',len(all_specs),[s['step'] for s in specs[::5]],192*len(all_specs),flush=True)
        return
    summary=a.summarize(fixed)
    best=max(fixed[::5],key=lambda r:r['success'])
    more=dict(total_episodes=summary['total_episodes']+sum(r['n'] for r in extras),
              reactive=[r for r in extras if r['channel']==5],legacy=extras[1])
    assert more['total_episodes']==3648 and len(more['reactive'])==3
    for filename,value in [('matrix.json',summary),('additional.json',more),('selected.json',best)]:
        if cmd=='check':
            assert group.load(out/filename)==value
        else:
            group.save(out/filename,value)
    from pairs142 import analyze
    from record142_check import inventory
    media=inventory(out)
    assert media['total']==more['total_episodes']
    paired=analyze(out,all_specs,bank['seeds'])
    overall=dict(episodes=media['total'],groups=len(all_specs),weights=[s['step'] for s in specs[::5]],
                 base=summary['total_episodes'],additional=media['total']-summary['total_episodes'],
                 degraded=[s['label'] for s in paired if s['review'].get('preview_error') or s['review'].get('handoff drift')],
                 review_count=sum(sum(s['review'].values()) for s in paired),
                 preview_errors=sum(s['review'].get('preview_error',0) for s in paired))
    for name,payload in [('paired.json',paired),('media.json',media),('overall.json',overall)]:
        if cmd=='check':
            assert group.load(out/name)==payload
        else:
            group.save(out/name,payload)
    print('All 19 conditions verified',overall,flush=True)
    return best
