"""Audit saved, real proposals. Old multi-turn choices and accepted onepass cases stay separate."""
from pathlib import Path
import sys,json,collections,itertools,statistics as st,re
import numpy as np
ROOT=Path(__file__).resolve().parent
M=ROOT.parent
V=M.parent/'handoff182/astra187/v2'
sys.path[:0]=list(map(str,[V.parent,M/'baseline183',M/'five182',M/'xlong186/evalext',M/'multi181']))
from flex187 import grouped
def load(f):return json.loads(f.read_bytes())
def study(official):
    failures=collections.Counter();total=collections.Counter();changes=[];calls=[];events={};limits={}
    for cat in (['live','matched187','ahead187'] if official else ['live']):
        for f in sorted((V/cat).glob('*/result.json')):
            d=f.parent;r=load(f);hs=r['history']
            if (r.get('protocol')=='onepass187')!=official:continue
            calls.append(len(hs))
            for i,group in itertools.groupby(enumerate(hs),lambda it:it[1]['start']):
                g=list(group);out=collections.Counter()
                for k,h in g:
                    total['reviews']+=1
                    if i==0 and k==0:
                        j=load(d/'frame-000.json')
                        lim=re.search(r'Remaining budget (\d+)',j['plan'])
                        if lim:limits[r['t']]=int(lim[1])
                    a=h['answer']
                    if a['decision']=='accept':continue
                    total['edit']+=1
                    if not official and k+1<len(hs) and hs[k+1]['start']==h['start']:
                        issue=load(d/f'frame-{k+1:03d}.json').get('issue')
                        out['error' if issue else 'rerender']+=1
                        if np.array_equal(np.load(d/f'frame-{k:03d}.npy'),np.load(d/f'frame-{k+1:03d}.npy')):out['identical']+=1
                    if r['policy']!='pi':continue
                    if official and not h['commit']['rejected']:continue
                    draft=np.load(d/f'frame-{k:03d}.npy')
                    converted,bad,flex=grouped('pi',draft,a['edits'],True)
                    failures['unresolved']+=len(bad)
                    failures['resolved']+=len(flex)
                    if flex:
                        failures['edits_helped']+=1
                        failures['fully_fixed']+=int(not bad)
                        changes.extend(x['deg']for x in flex)
                    for slot,arm,msg in bad:
                        fields=set(e['target']for e in a['edits']if e['slot']==slot and e['arm']==arm)
                        failures['explicit_rotation' if 'rotation'in fields else 'position']+=1
                    if official:assert len(h['commit']['rejected'])==len(bad)+len(flex)
                if len(g)>=7:events[f'{d.name}-{i}']=dict(n=len(g),**out)
    return dict(n=len(calls),reviews=total,failures=failures,angles=np.percentile(changes,[0,25,50,75,90,100]).round(2).tolist() if changes else [],limits=limits,calls=dict(collections.Counter(calls)),episodes=events)
if __name__=='__main__':
    a={'old':study(False),'official':study(True)}
    (ROOT/'reason187.json').write_text(json.dumps(a,indent=1))
    print(json.dumps(a))
