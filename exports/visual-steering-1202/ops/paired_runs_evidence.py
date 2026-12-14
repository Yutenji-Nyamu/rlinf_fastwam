"""Build the lightweight catalogue and the full scalar/config archive from the same run snapshot."""
from paired_runs_archive import *
import csv, io, statistics, sys, tarfile
from paired_runs_traces import runs
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator, SCALARS

root=STAGE/"evidence"/"experiments"
light=STAGE/"catalogue"
def save_csv(p,head,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    stream=io.StringIO()
    w=csv.writer(stream,lineterminator='\n')
    w.writerow(head)
    w.writerows(rows)
    p.write_bytes(check(stream.getvalue().encode()))
def collect():
    inventory=[]
    outcomes={}
    taskrows={}
    weights=read(STAGE/'prompts/evaluation-map.json')
    for split,name,d,s in runs():
        results=[read(f) for f in sorted(d.glob('seed-*/result.json'))]
        assert sum(int(i['native_success'])for i in results)==s['success'] and len(results)==s['n']
        for r in results:
            outcomes.setdefault(split,[]).append((name,r['seed'],int(r['native_success']),r['steps'],r['calls'],r.get('interventions',''),round(r.get('seconds',0),3)))
        model=weights.get(name,{})
        ref=model.get('path')or ('experts/action-expert-raw/'+str(model['action_expert_step']) if 'action_expert_step' in model else model.get('base')or 'experts/raw/'+name.split('-')[2])
        inventory.append((split,name,s["n"],s["success"],round(100*s['success']/s['n'],3),ref))
    save_csv(light/'evaluations.csv',['split','run','episodes','success','percent','weights'],inventory)
    for split,rows in outcomes.items():
        save_csv(light/(split+'-results.csv'),['run','seed','native_success','steps','calls','interventions','seconds'],rows)
    assert sum(len(rows)for key,rows in outcomes.items() if key!='dev')==6048
    put(light/'evaluated-weights.json',weights)
    train=[]
    for key,j in jobs():
        cs=checkpoints(j)
        if not cs:continue
        cutoff=cs[-1][0]
        dst=root/"training"/key/j.name
        dst.mkdir(parents=True,exist_ok=True)
        fit=read(j/'fit-curve.json') if (j/'fit-curve.json').is_file()else {}
        points={int(s):v for s,v in fit.get('step_losses',[]) if s<=cutoff}
        tags={}
        for launch in sorted(j.glob('launches/*/driver-identity.json')):
            pid=read(launch)['pid']
            for f in sorted((j.parent/'tensorboard').glob(f'events.out.tfevents.*.{pid}.*')):
                evt=EventAccumulator(str(f),size_guidance={SCALARS:0}).Reload()
                for k in evt.Tags()['scalars']:
                    if not k.startswith(('train/','time/','perf/')):continue
                    for e in evt.Scalars(k):
                        if e.step+1<=cutoff:
                            tags.setdefault(k,{})[e.step+1]=e.value
        points.update(tags.pop('train/loss',{}))
        save_csv(dst/'updates.csv',['step','loss',*sorted(tags)],((s,points[s],*(tags[k].get(s,'')for k in sorted(tags))) for s in sorted(points)))
        windows=[]
        for start in range(1,cutoff+1,100):
            vals=[points[s] for s in range(start,start+100) if s in points]
            if vals:windows.append([j.name,start,min(start+99,cutoff),len(vals),format(statistics.mean(vals),'.10g')])
        taskrows.setdefault(key,[]).extend(windows)
        train.append([key,j.name,cutoff,len(cs),len(points),len(windows),format(statistics.mean([points[s]for s in sorted(points)[-500:]]),'.10g')if points else ''])
        for pat in ('recipe.json','*pools*.json','windows.json','activation-policy*.json','trainable-scope.json','vision-cache-*.json','checkpoint-loss-history.json','selected*.json','fit-curve.json'):
            for f in j.glob(pat):
                put(dst/f.name,read(f))
        if (j/'fit-curve.png').is_file():shutil.copyfile(j/'fit-curve.png',dst/'fit-curve.png')
        if (j/'performance.jsonl').exists():
            with (dst/'performance.jsonl').open('wb')as out:
                for line in (j/'performance.jsonl').open('rb'):
                    if not line.endswith(b'\n'):continue
                    data=json.loads(line)
                    if data.get('step',0)<=cutoff:out.write(encode(data))
        print('PACK',key,j.name,len(points),cutoff,flush=True)
    save_csv(light/'training.csv',['task','job','snapshot_step','resume_checkpoints','logged_updates','windows','loss_last_500_logged'],train)
    for k,v in taskrows.items():save_csv(light/(k+'-loss.csv'),['job','first','last','logged_updates','mean_loss'],v)
    # Short experiments use their own output schemas. Only substantive measurements are included.
    experiments=[]
    for parent in [Q,Z]:
        for child in parent.iterdir():
            if not child.is_dir() or not re.search('trial|perf|hotspot|audit|qkv|memory|prefetch|speed-|input-research|slot2-training|slot3-training',child.name):continue
            for f in sorted(child.rglob('*.json')):
                if not re.fullmatch(r'(?:series|cases|selected|selection|results|trace-summary|phases|measurement|comparison|confirmed-extra|grads|performance-policy|metrics-\d+|rank-\d+|scores)\.json',f.name):continue
                if 'scratch' in f.parts or f.stat().st_size>12<<20:continue
                rel=f.relative_to(Q)
                put(root/'performance'/rel,read(f))
                experiments.append(rel.as_posix())
    put(light/'timing-files.json',experiments)
    print('INDEX',len(experiments),len(train),sum(t[4]for t in train),flush=True)
    shutil.copytree(light,root/'catalogue',dirs_exist_ok=True)
    with tarfile.open(STAGE/'catalogue.tgz','w:gz')as tar:
        for f in sorted(light.iterdir()):
            assert f.stat().st_size<500000
            tar.add(f,arcname=f.name)
    for d in [root/'training',root/'performance']:
        with zipfile.ZipFile(d.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED,compresslevel=3)as z:
            for f in sorted(d.rglob('*')):
                if f.is_file():z.write(f,f.relative_to(root).as_posix())
    dest=STAGE/'evidence-release'/'experiments'
    dest.mkdir(parents=True,exist_ok=True)
    for f in root.glob("*.zip"):shutil.copyfile(f,dest/f.name)
    shutil.copytree(light,dest/'catalogue',dirs_exist_ok=True)
    print('DONE',sum(t[4]for t in train),flush=True)
if __name__=='__main__':collect()
