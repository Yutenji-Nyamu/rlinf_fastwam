"""Join treatment runs to the original 50k panel, retaining numerical evidence only."""
from pathlib import Path
from statistics import median
import sys,json

BASE=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_bytes())
def summary(data,flags,follow):
    original={('抽屉 交接 提篮 双罐 扫码'.split().index(r['task']),r['seed']):r for r in read(BASE/'all240-188.json')}
    tests=[]
    byscene={(r['t'],r['s']):r for r in flags}
    for r in data['rows']:
        i=r['task'],r['seed']
        old=original[i];h=byscene[i]
        assert old['astra']==r['old'] and old['steps']==r['before'] and h['success']==r['new']
        a=r.get('probe')or {}
        pts=a.get('points',[])
        assert all(len(z)==7 for z in pts)
        tests.append(dict(t=i[0],s=i[1],group=old['group'],gar=old['gar'],rule=old['rule'],
            old=bool(r['old']),new=bool(r['new']),calls=[r['old_calls'],r['calls']],steps=[r['before'],r['steps']],
            before=[k['moves']for k in old['segments']],after=r['segments'],alarm=h['alarm'],
            delta=a.get('first_max_delta'),probe=pts,xyz=follow[f'{i[0]}-{i[1]}-pi']))
    assert len(tests)==len(byscene)==len(follow)==32
    def tally(rows):
        return dict(scenes=len(rows),before=sum(r['old']for r in rows),after=sum(r['new']for r in rows),
            calls=[sum(r['calls'][i]for r in rows)for i in (0,1)],
            rollback=sum(any('退'in line for line in r['after'])for r in rows),
            over10=sum(r['calls'][1]>10 for r in rows))
    flags={'4+ in one observation':lambda r:max(map(len,r['after']))>3,
           '11+ in one episode':lambda r:r['calls'][1]>10,'rollback':lambda r:any('退'in line for line in r['after']),
           'alerted':lambda r:bool(r['alarm']),'all':lambda r:True}
    measures={k:tally([r for r in tests if f(r)])for k,f in flags.items()}
    measures.update({k:tally([r for r in tests if r['group']==k])for k in sorted({r['group']for r in tests})})
    pts=[pt for r in tests if r['delta'] is not None and r['delta']<=1e-5 for pt in r['probe']]
    def compare(pts):
        report=dict(n=len(pts),single_better=sum(p[5]<p[6]for p in pts),all_better=sum(p[6]<p[5]for p in pts))
        if pts:
            report['medians_mm']=[round(median(p[k]for p in pts),3)for k in (4,5,6)]
            report['half']=[sum(p[k]*2<=p[4]for p in pts)for k in (5,6)]
        return report
    meta=dict(protocol=data['protocol'],wall=data['wall_s'],ckpt=data['ckpt'],usage=[data['prior'],data['current']],
        metrics=measures,probe=compare(pts),large=compare([p for p in pts if p[4]>=100]),small=compare([p for p in pts if 10<=p[4]<100]),
        first_equal=sum(r['delta'] is not None and r['delta']<=1e-5 for r in tests))
    return dict(meta=meta,rows=tests)

if __name__=='__main__':
    x=read(Path(sys.argv[1]))
    d=summary(x,x['alerts'],x['follow'])
    (BASE/'review32-receipt.json').write_text(json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf8')
    print(json.dumps(d['meta'],ensure_ascii=False))
