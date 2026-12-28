"""Recreate the 182 comparison from one mid report (or follow185.csv) and three final JSON reports."""
import csv, json, statistics, sys
from pathlib import Path

def table(paths):
    first, *others = paths
    mid = (list(csv.DictReader(first.read_text().splitlines())) if first.suffix == '.csv'
           else json.loads(first.read_bytes())['rows'])
    def key(r):
        return r['stage'],int(r['seed']),int(r['clock']),int(r['slot']),int(r['col']),round(float(r['goal_gap_deg']),4)
    reports = {100000: mid}
    for path in others:
        doc = json.loads(path.read_bytes())
        assert doc['groups'] == 778 and doc['probes'] == 3215
        reports[int(doc['step'].split('_')[-1])] = doc['rows']
    assert set(reports) == {100000,177500,180000,200000} and len(mid) == 778
    yield ['ckpt','task_or_stage','n','gain_pct','outside_pct','under_half','rmse_deg']
    for step,rows in sorted(reports.items()):
        assert sorted(map(key,rows)) == sorted(map(key,mid))
        for label in ['all','0','1','2','3','4',*sorted(set(r['stage'] for r in rows))]:
            group=[r for r in rows if label in ('all',r['stage'],r['stage'][0])]
            def metric(name,scale=100):
                return round(statistics.median(float(r[name]) for r in group)*scale,3)
            yield [step,label,len(group),metric('gain'),metric('outside'),
                   sum(float(r['gain'])<.5 for r in group),metric('rmse_deg',1)]

if __name__=='__main__':
    csv.writer(sys.stdout,lineterminator='\n').writerows(table(list(map(Path,sys.argv[1:]))))
