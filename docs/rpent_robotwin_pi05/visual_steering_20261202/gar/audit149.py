"""Compare only scored, fully recorded seeds from the new controller to the same original 48k seeds."""
from collections import Counter
from pathlib import Path
import json,datetime,sys
def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(s)for s in p.read_bytes().splitlines()]
def audit(root):
    first=root/'one-selection149front'
    prior=root/'one-selection143'
    def directory(folder,mode):
        s,=[s for s in read(folder/'candidates-all.json') if s['step']==48000 and s['mode']==mode]
        return folder/'rollouts'/s['label']/'formal/A'
    old=directory(prior,'reactive');auto=directory(prior,'guided-k0');new=directory(first,'reactive')
    scores={};outcomes=Counter();reviews=Counter();extras=0;events=[];meta=[]
    known={p.name for p in old.glob('seed-*')}
    assert len(known)==192
    for case in sorted(new.glob('seed-*'),key=lambda f:int(f.name[5:])):
        assert case.name in known
        if not (case/'group141.json').exists():continue
        row=read(case/'result.json')
        seed=row['seed']
        assert case.name==f'seed-{seed}' and 0<row['steps']<=700
        meta.append((case/'group141.json').stat().st_mtime)
        current,orig,base=[read(f/'initial.json')for f in [case,old/case.name,auto/case.name]]
        assert current['checkpoint']==orig['checkpoint']==base['checkpoint']
        assert all(current[k]==orig[k]==base[k]for k in ['seed','goal','task','language_protocol','horizon','denoising_steps','limit'])
        assert current['limit']==700 and current['horizon']==50 and current['denoising_steps']==1
        assert (case/'review142.mp4').stat().st_size>0 and (case/'executed142.npz').stat().st_size>0
        chunks=lines(case/'chunks.jsonl');data=lines(case/'reaction.jsonl')
        assert len(chunks)==len(data)==row['calls']
        assert chunks[0]['noise_seed']==lines(old/case.name/'chunks.jsonl')[0]['noise_seed']
        end=0
        for x,c in zip(data,chunks):
            assert c['start']==x['start']==end and x['executed_goals']==c['gar']['goals']
            assert c['noise_seed']==x['noise'] and (case/f'input-{end:04d}.npz').is_file()
            assert end<c['end']<=end+50
            end=c['end']
            outcomes[x['outcome']]+=1
            extras+=x['extra_calls']
            if x['decision']['route']=='review':reviews[x['decision']['reason']]+=1
            if x['outcome']!='autonomous':
                events.append(dict(seed=seed,start=x['start'],route=x['decision']['route'],outcome=x['outcome'],
                                   why=[v['why']for v in x['attempts']],goals=len(x['executed_goals'])))
        assert end==row['steps']
        scores[seed]=[bool(read(d/case.name/'result.json')['native_success'])for d in (auto,old,new)]
    def diff(i):
        return dict(baseline=sum(x[i]for x in scores.values()),rescued=[k for k,x in scores.items() if x[2] and not x[i]],
                    lost=[k for k,x in scores.items()if x[i]and not x[2]])
    stamp=datetime.datetime.fromtimestamp(max(meta),datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')if meta else None
    result=dict(last_scored=stamp,target=192,scored=len(scores),success=sum(x[2]for x in scores.values()),
               failed=[k for k,x in scores.items() if not x[2]],vs_auto=diff(0),vs_previous=diff(1),outcomes=dict(outcomes),
               review=dict(reviews),extra_calls=extras,events=events)
    if (first/'overall.json').exists():
        assert result['scored']==192 and read(first/'overall.json')['success']==result['success']
    return result
if __name__=='__main__':
    here=Path(__file__).resolve().parent
    root=Path(sys.argv[1])if sys.argv[1] not in ('check','start')else here.parent
    result=audit(root)
    (here/'queue149.json').write_text(json.dumps(result,indent=1)+'\n')
    print({k:v for k,v in result.items()if k!='events'},flush=True)
