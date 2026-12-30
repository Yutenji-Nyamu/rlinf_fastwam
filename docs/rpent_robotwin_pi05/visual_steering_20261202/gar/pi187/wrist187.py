"""Re-evaluate failed wrist goals without executing unsafe edits or resampling the policy."""
from why187 import *
from lanes187 import select
def audit():
    stats=[]
    refs=select()[0]
    assert len(refs)==240
    for k,d in sorted(refs.items()):
        r=load(d/'result.json')
        for j,h in enumerate(r['history']):
            if not h['commit']['rejected']:continue
            edits=h['answer']['edits']
            v,bad,flex=grouped('pi',np.load(d/f'frame-{j:03d}.npy'),edits,True)
            n=len(h['commit']['rejected'])
            assert len(bad)+len(flex)==n
            explicit=0
            for slot,arm,msg in bad:
                explicit+=int(any(e['slot']==slot and e['arm']==arm and e['target']=='rotation' for e in edits))
            stats.append(dict(t=r['t'],s=r['seed'],review=j,success=r['success'],n=n,explicit=explicit,
                              position=len(bad)-explicit,relaxed=flex))
    def report(a):
        angles=[k['deg']for r in a for k in r['relaxed']]
        return dict(episodes=len({(r['t'],r['s'])for r in a}),decisions=len(a),original=sum(r['n']for r in a),
            explicit_left=sum(r['explicit']for r in a),position_left=sum(r['position']for r in a),
            relaxed=len(angles),within_deg={cap:sum(v<=cap for v in angles)for cap in (10,15,20,30,45)},
            median=round(st.median(angles),2)if angles else None,max=max(angles,default=0))
    return dict(totals=report(stats),tasks=[report([r for r in stats if r['t']==t])for t in range(5)],
        failures=report([r for r in stats if not r['success']]),rows=stats)
if __name__=='__main__':
    a=audit()
    print(a['totals'])
    (ROOT/'wrist187.json').write_text(json.dumps(a))
