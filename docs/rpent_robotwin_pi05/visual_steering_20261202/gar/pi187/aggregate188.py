"""Aggregate tracking188, prompt188 and masks188 outputs for the 50k review."""
from pathlib import Path
from statistics import median
import sys,json

def stats(z):
    def med(k):return round(median(a[k] for a in z),2)
    return dict(n=len(z),requested_from_original_mm=med(3),requested_from_gar_mm=med(4),
                ik_position_mm=med(9),max_ik_position_mm=max(a[9] for a in z),ik_to_gar_mm=med(10),
                requested_from_physics_mm=med(5),gar_to_motor_target_mm=med(6),
                motor_target_to_measured_mm=med(7),gar_to_measured_mm=med(8),
                half_in_plan=sum(a[4]<=a[3]*.5 for a in z),half_in_execution=sum(a[5]<=a[3]*.5 for a in z))

def bins(v):return [v[0],sum(v[1:3]),sum(v[3:6]),sum(v[6:11]),sum(v[11:21])]
def distance(x,y):
    return round(sum(abs(a/sum(x)-b/sum(y)) for a,b in zip(x,y))*.5,5)

def gather(folder):
    tr=json.loads((folder/'audit188-tracking188.json').read_bytes())
    assert len(tr)==240
    pilot=json.loads((folder/'pilot188/reviewed.json').read_bytes())
    counts=[json.loads(l[5:])for l in (folder/'audit188-counts188.log').read_text().splitlines()if l.startswith('DRAW ')]
    z=[a for r in tr for a in r['points']if a[3]>=20]
    case=json.loads(Path(__file__).with_name('cases50.json').read_bytes())
    win=case['groups']['win']
    def fold(s):
        h=win[s]['hist']
        return [*h[1:4],sum(h[4:])]
    for d in counts:
        v=d['bins']=bins(d['count'])
        assert sum(v)==64000
        d['pct']=[round(k/640,2)for k in v]
        d['tv_win_edits']=distance(v[1:],fold('edits'))
        d['tv_win_final']=distance(v[1:],fold('effective'))
    return dict(tracking=dict(total=sum(len(r['points'])for r in tr),threshold_mm=20,
            all=stats(z),won=stats([a for r in tr if r['a']for a in r['points']if a[3]>=20]),
            lost=stats([a for r in tr if not r['a']for a in r['points']if a[3]>=20])),
            pilot=[{k:r[k]for k in ['case','original','decision','old','now','usage','seconds']}for r in pilot],
            simulations=counts)

if __name__=='__main__':
    print(json.dumps(gather(Path(sys.argv[1])),ensure_ascii=False,indent=2))
