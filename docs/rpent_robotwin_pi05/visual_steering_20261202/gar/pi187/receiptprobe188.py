"""Short isolated re-reads. Reuse identical prompts, images and schema except the numerical feedback."""
from pathlib import Path
import json,sys
from concurrent.futures import ThreadPoolExecutor
from prompt188 import reread
from collections import Counter

def select(rows):
    # One observation per episode. Within each task, prefer instances where no target got closer.
    seen=set();per=Counter()
    def key(x):
        return any(v[3]<v[2] for v in x['points']),x['turn'],x['s']
    for x in sorted(rows,key=key):
        pair=x['t'],x['s']
        if per[x['t']]>=2 or pair in seen:continue
        if max(v[2]for v in x['points'])<10:continue
        seen.add(pair);per[x['t']]+=1
        yield x
if __name__=='__main__':
    loc=Path(sys.argv[1]).resolve()
    out=loc/'numerical188'
    out.mkdir(exist_ok=True)
    control=sys.argv[2:]==['baseline']
    dry=not control and sys.argv[2:]!=['review']
    rows=json.loads((loc/'plan-gap-after.json').read_bytes())
    def test(x):
        t,s,i=x['t'],x['s'],x['turn']
        src=loc/'astra187/pure188'/f'{t}-{s}'/x['key']
        old=json.loads((src/'result.json').read_bytes())
        assert old['input_sha']==x['key'] and src.parent.parent.name=='pure188'
        a=reread(src,old,[t,s,i],'' if control else x['text'],out,dry)
        if dry:return a
        return dict(t=t,s=s,round=i,prior=x['next'],now=a['answer']['decision'],sentence=x['text'],why=a['answer']['note'],
                    old=a['old'],new=a['now'],usage=a['usage'])
    assert 'success' not in str(select.__code__.co_names)
    with ThreadPoolExecutor(4) as p:
        report=list(p.map(test,select(rows)))
    if not dry:(out/('baseline.json' if control else 'outcomes.json')).write_text(json.dumps(report,ensure_ascii=False),encoding='utf8')
    print(len(report),Counter((x.get('prior'),x.get('now'))for x in report))
