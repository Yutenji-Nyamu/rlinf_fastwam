"""Read-only audit of pi187 budget10 traces. Run with the completed episode folder as argv[1]."""
from pathlib import Path
import sys,json,collections,math
def audit(out):
    rows=[json.loads(f.read_bytes())for f in sorted(out.glob('[0-4]-*-pi/result.json'))]
    assert rows and len({r['revision']for r in rows})==1
    assert len({(r['t'],r['seed'])for r in rows})==len(rows)
    assert all(r['protocol']=='budget10' and r['calls']==len(r['history'])<=10 for r in rows)
    def summary(group):
        return dict(episodes=len(group),success=sum(int(r['success'])for r in group),
                    calls=sum(r['calls']for r in group),cap=sum(r['calls']==10 for r in group))
    edits=[h for r in rows for h in r['history'] if h['answer']['decision']=='edit']
    counts=[len(set((x['slot'],x['offset'])for x in h['commit']['goals']))for h in edits]
    assert all(h.get('repair_service',{}).get('count')==n for h,n in zip(edits,counts)if n>20)
    assert all(h['version']<=3 for r in rows for h in r['history'])
    def same(r):
        return any(h['version']==3 for h in r['history'])
    def stalled(h):
        return h['commit'].get('feedback','').startswith(('新稿几乎没变','本次要求均未生效','重复了上次要求'))
    def double(r):
        return any(y['version']>1 and x['start']==y['start'] and stalled(x)and stalled(y)
                   for x,y in zip(r['history'],r['history'][1:]))
    def check(fn):return summary([r for r in rows if fn(r)])
    return dict(sha256=rows[0]['revision'],all=summary(rows),
        tasks=[check(lambda r:r['t']==i)for i in range(5)],
        at_least_calls={n:check(lambda r:r['calls']>=n)for n in range(1,11)},
        at_least_one_third_review=check(same),two_unchanged=check(double),
        one_unchanged=check(lambda r:any(map(stalled,r['history']))),
        at_least_one_over20=check(lambda r:any(len(h['commit']['goals'])>20 for h in r['history'])),
        edits=len(edits),goals_total=sum(counts),p95=sorted(counts)[math.ceil(.95*len(counts))-1],
        over20=sum(c>20 for c in counts),hist=dict(sorted(collections.Counter(counts).items())),
        bins=['0','1-2','3-5','6-10','11-20','21+'],
        bin_counts=[sum(y<=c<x for c in counts)for y,x in [(0,1),(1,3),(3,6),(6,11),(11,21),(21,1000)]])
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1]))))
