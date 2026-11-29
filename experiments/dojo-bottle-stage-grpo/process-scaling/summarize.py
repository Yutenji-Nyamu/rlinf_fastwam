import json,time
from pathlib import Path
from statistics import mean
s=Path(__import__('os').environ['DOJO_SCALING_DIR'])
def get(p):return json.loads(p.read_bytes())
samples=[json.loads(l) for l in (s/'vram.jsonl').read_text().splitlines() if l.endswith('}')]
cases=[];details={};policy={}
for g in (5,6):
    for base in sorted((s/f'gpu{g}').glob('workers*')):
        n=int(base.name[7:])
        if not (base/'case.json').exists():continue
        run=get(base/'case.json');summary=dict(gpu=g,processes=n,lanes=run.get('widths') or 32//n,reports=run['reports'])
        cases.append(summary)
        mem=[x['cards'][str(g)] for x in samples if str(g) in x['cards'] and run['start']<=x['time']<=run['end']]
        if mem:summary.update(device_peak_gib=round(max(m[0] for m in mem)/1024,2),gpu_util_mean_pct=round(mean(m[2] for m in mem),1))
        if run['reports']!=n:continue
        rec=[get(base/f'part{i}/result.json') for i in range(n)]
        end=max(x['end'] for x in rec);go=min(x['go'] for x in rec)
        def flatten(key):return [v for x in rec for v in x[key]]
        slots=[]
        for item in rec:
            for lane in range(len(item['delivered'])):
                slots.append([(c['counts'][lane],c['bottles'][lane],c['success'][lane]) for c in item['chunks']])
        details[g,n]=dict(digest=flatten('stage_mask_digest'),slots=slots,ids=flatten('delivered'),layouts=flatten('layouts'),prompts=flatten('prompts'))
        summary.update(cold_s=round(end-run['start'],2),launch_reset_s=round(go-run['start'],2),replay_s=round(end-go,2),
             actions=sum(z[-1][0] for z in slots),bottles=sum(z[-1][1] for z in slots),successes=sum(z[-1][2] for z in slots),
             cpu_cores=round(sum(x['cpu_seconds'] for x in rec)/(end-go),2), host_pss_gib=round(sum(x['pss_KiB'] for x in rec)/1024**2,2))
        summary['worker_active_s']=[dict(lanes=len(x['delivered']),active_s=round(sum(c['seconds'] for c in x['chunks']),2),elapsed_s=round(x['end']-x['go'],2)) for x in rec]
    base=s/f'policy/gpu{g}'
    if (base/'result.json').is_file():
        v=get(base/'result.json');games=v['rows']
        policy[g]=dict(processes=v['processes'],reset_s=round(v['go']-v['ready'],2),play_s=round(v['end']-v['go'],2),reset_and_play_s=round(v['end']-v['ready'],2),successes=sum(v['success']),bottles=round(mean(x['bottles'] for x in games),3),actions=sum(x['actions'] for x in games),inference_s=round(sum(x['inference_s'] for x in v['timeline']),2),per_layout=[dict(index=i,success=bool(v['success'][i]),actions=row['actions'],bottles=row['bottles']) for i,row in enumerate(games)])
reference=details.get((6,1)) or details.get((5,2)) or next(iter(details.values()),None)
if reference:
    for row in cases:
        item=details.get((row['gpu'],row['processes']))
        if item:
            row.update(identical_layouts_and_prompts=all(item[k]==reference[k] for k in ('ids','layouts','prompts')),identical_stage_rewards_and_terminal_masks=sum(a==b for a,b in zip(item['digest'],reference['digest'])),identical_chunk_outcomes=sum(a==b for a,b in zip(item['slots'],reference['slots'])),valid_groups=sum(len(set(item['layouts'][i:i+8]))==1 and len(set(item['prompts'][i:i+8]))==1 for i in range(0,32,8)))
comparison={}
if len(policy)==2:
    a,b=[get(s/f'policy/gpu{g}/result.json') for g in (5,6)]
    a_w,b_w=a['success'],b['success']
    comparison=dict(same_layouts_and_prompts=all(a[k]==b[k] for k in ('delivered','layouts','prompts')),both=sum(x and y for x,y in zip(a_w,b_w)),only_gpu5=sum(x and not y for x,y in zip(a_w,b_w)),only_gpu6=sum(y and not x for x,y in zip(a_w,b_w)),neither=sum(not x and not y for x,y in zip(a_w,b_w)))
out=dict(cases=cases,eight_capacity=get(s/'gpu5/eight-memory.json') if (s/'gpu5/eight-memory.json').exists() else None,policy=policy,paired=comparison,released=all((s/f'gpu{g}/released.json').exists() for g in (5,6)))
measured=s/'gpu5/workers8/capacity.json'
if measured.exists():out['eight_admission_test']=get(measured)
(s/'summary.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out))
