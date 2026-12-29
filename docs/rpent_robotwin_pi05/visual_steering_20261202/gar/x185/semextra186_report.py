"""Small public evidence for the 16 additional sparse-teacher searches."""
import csv,sys,json
from collections import Counter
from statistics import median
from semextra186 import OUT,CASES,se


def rows():
    for t,s in sorted(CASES):
        candidates={}
        checks={}
        for p in sorted(OUT.glob(f'*/{t}-{s}.json')):
            rec=se.read(p)
            assert (rec['t'],rec['seed'])==(t,s)
            tag=p.parent.name
            if tag.startswith('verify'):
                for trial in rec['results']:
                    assert trial['name'] not in checks
                    checks[trial['name']]=trial
            else:candidates[tag]=rec
        assert set(checks)<=set(candidates)
        found=0
        for tag,z in sorted(candidates.items()):
            trial=checks.get(tag)
            edits=z['edits']
            grouped=z['guides']+len(edits)
            if trial:
                assert trial['command']==z['sha'] and z['stable'] and trial['planned']==z['n']
                assert trial['goals']==grouped and trial['error']<=1e-5
            verified=trial is not None and trial['ok'] and trial['stable'] and trial['n']==z['n']
            found+=int(verified)
            assert found<=1
            yield dict(t=t,seed=s,trial=tag,source=z['source'],speed=z['speed'],budget=z['points'],
                       amount=z['amount'],feedback=int(z['feedback']),initial_guides=z['guides'],
                       extra=len(edits),total=grouped,steps=z['n'],ok=int(z['ok']),stable=int(z['stable']),
                       check_steps=trial['n'] if trial else '',verified=int(verified) if trial else '',
                       corrections='|'.join(d['name']+'@'+str(d['at']) for d in edits),
                       source_sha256=z['source_hash'],command_sha256=z['sha'])


def main():
    data=list(rows())
    chosen=[d for d in data if d['verified']==1]
    if '--csv' in sys.argv:
        writer=csv.DictWriter(sys.stdout,fieldnames=list(data[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
    elif '--selected' in sys.argv:
        selected=[]
        for d in chosen:
            z=se.read(OUT/d['trial']/f"{d['t']}-{d['seed']}.json")
            fields=('n0','targets','edits','events','first_adjustments','xy_mm','cube','face')
            assert len({(p['arm'],p['step'],p['kind']=='opening')for p in z['targets']})==d['initial_guides']
            selected.append({**d,**{k:z[k]for k in fields if k in z}})
        print(json.dumps(selected,allow_nan=False,separators=(',',':')))
    else:
        print('first trials / success / stable / checked / verified',len(data),
              sum(d['ok']for d in data),sum(d['stable']for d in data),
              sum(d['verified']!=''for d in data),len(chosen))
        print('verified by task',dict(Counter(d['t'] for d in chosen)))
        print('verified by method',dict(Counter(d['trial'] for d in chosen)))
        print('remaining',sorted(set(CASES)-{(d['t'],d['seed'])for d in chosen}))
        if chosen:
            goals=[d['total']for d in chosen]
            print('goals min / median / max',min(goals),median(goals),max(goals))
            for d in chosen:print(*(d[k]for k in ['t','seed','trial','total','steps','corrections']))


if __name__=='__main__':main()
