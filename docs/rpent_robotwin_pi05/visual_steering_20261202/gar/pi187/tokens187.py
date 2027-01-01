"""Read the actual evaluator receipts. A cached input is a subset of input. Replays are excluded."""
from lanes187 import *
import json,collections,itertools,statistics,hashlib,re
from receipt187 import used
def compute(records):
    rows=[];freq=collections.Counter();calls=[]
    for d in records:
        obj=w.read(d/'result.json');hs=obj['history'];prior=None
        episode=dict(t=obj['t'],seed=obj['seed'],success=bool(obj['success']),steps=obj['steps'],totals=used([obj])['tally'])
        episode.update(decisions=len(hs),stages=len({h['start']for h in hs}),invalid=0)
        for j,h in enumerate(hs):
            a=h['answer'];v=a['usage'];p=d/f'frame-{j:03d}.json'
            assert hashlib.sha256(p.read_bytes()).hexdigest()==a['input_sha']==h['input']
            x=w.read(p);same=bool(j and hs[j-1]['start']==h['start'])
            imgs=x['images'];assert len(imgs)==4
            repeats=[imgs[i]==prior['images'][i]for i in range(4)]if prior else [False]*4
            seq=[json.loads(row)for row in x['plan'].splitlines()if re.match(r'^\[\d+,',row)]
            lim=int(re.search('Remaining budget (\\d+)',x['plan'])[1])
            inv=h['commit']['status']=='unchanged_invalid'
            episode['invalid']+=int(inv)
            calls.append(dict(t=obj['t'],slot=h['start'],tokens=v['input_tokens'],out=v['output_tokens'],cached=v['cached_input_tokens'],
                invalid=inv,chars=len(x['plan']),decision=a['decision'],edits=len(a['edits']),same=same,reimg=sum(repeats),
                three=all(repeats[:3]),four=all(repeats),n=len(seq),past=sum(row[0]>lim for row in seq),
                past_goals=sum(e['slot']>lim for e in a['edits']),feedback=len(str(x['prior'])),seconds=a['seconds']))
            freq[h['commit']['status']]+=1
            prior=x
        rows.append(episode)
    def agg(rr):
        n=len(rr)
        t={a:sum(q['totals'][a] for q in rr)for a in ('calls','input_tokens','cached_input_tokens','output_tokens','seconds')}
        t['seconds']=round(t['seconds'],1)
        t['uncached']=t['input_tokens']-t['cached_input_tokens']
        return dict(n=n,success=sum(v['success']for v in rr),all=t,per_episode={k:round(v/n,2)for k,v in t.items()})
    def sums(k):return sum(c[k]for c in calls)
    return dict(stats=agg(rows),by_task=[agg([r for r in rows if r['t']==i]) for i in sorted(set(r['t']for r in rows))],
        calls_per_scene=dict(collections.Counter(r['decisions']for r in rows)),decisions=dict(freq),
        percentiles={k:np.percentile([c[k]for c in calls],[0,50,95,100]).round(2).tolist()for k in ['tokens','out','seconds','chars','n','feedback']},
        repeats=dict(stages=sum(z['stages']for z in rows),resubmits=sums('same'),same_rgb=sums('three'),same_four=sums('four'),input_same_obs=sum(c['tokens'] for c in calls if c['same'])),
        extra=dict(invalid=sum(c['tokens']for c in calls if c['invalid']),clipped_rows=sums('past'),clipped_edits=sums('past_goals'),row_count=sums('n'),edits=sums('edits'),calls_with_past=sum(int(c['past']>0)for c in calls)),
        top=sorted(rows,key=lambda r:-r['totals']['input_tokens'])[:4])
def overview(episodes):
    """Compact live totals, derived from the existing answers only. Never enqueue an inference."""
    if not episodes:return {}
    segments=0;spent=sum(r['calls']for r in episodes)
    stats=collections.Counter()
    for scene in episodes:
        previous=None
        for h in scene['history']:
            again=previous==h['start']
            segments+=int(not again)
            answer=h['answer'];m=answer['usage']
            i=m['input_tokens'];cached=m['cached_input_tokens']
            stats['uncached_inputs']+=i-cached
            stats['isolated_inputs']+=int(answer.get('workspace')=='isolated-v1')
            stats['later_review_tokens']+=i*int(again)
            stats['invalid_goal_tokens']+=i*int(h['commit']['status']=='unchanged_invalid')
            previous=h['start']
    return dict(**stats,segments=segments,extra_calls=spent-segments,per_episode_uncached=round(stats['uncached_inputs']/len(episodes),2),
      reviews_per_episode=round(spent/len(episodes),3),per_call_input=round(used(episodes)['tally']['input_tokens']/spent,2) if spent else 0,
      tail_calls=max(r['calls']for r in episodes),at_limit=sum(r['calls']==(12 if r.get('protocol')=='budget12' else 10)for r in episodes))

def run():
    data={}
    for side in ('pi','x'):
        data[side]=compute(list(select(side)[0].values()))
    folder=U/'bound8'
    pairs=sorted(folder.glob('*-pi/result.json'))
    source=select()[0]
    data['bounded8']=compute([p.parent for p in pairs])
    data['reference8']=compute([source[p.parent.name]for p in pairs])
    assert data['pi']['stats']['n']==240
    return data
if __name__=='__main__':print(json.dumps(run()))
