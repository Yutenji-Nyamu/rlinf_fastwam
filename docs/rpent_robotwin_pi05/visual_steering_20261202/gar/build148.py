"""Rebuild the local comparison viewer with no web dependencies.
Use the provided pairs148.json or regenerate it from the 147 per-pair records.
"""
import argparse
from pathlib import Path
from collections import Counter
import json
here=Path(__file__).resolve().parent

def make(site,films=None):
    ids=json.loads((here/'films148.json').read_bytes())
    if films:
        data=[]
        for key in ids:
            r=json.loads((films/(key+'.json')).read_bytes())
            record={k:r[k]for k in ('id','weight','seed','name','label','kind','focus','common','note','outcomes','n')}
            record['cues']=[dict(start=e['t'],kind=e['route'],steps=[
                [a['step'],a['role'],None if a['arm']else round(a['generated'][0]*100,1)]
                for a in e['goals']if a['executed']])for e in r['events']]
            data.append(record)
    else:
        data=json.loads((here/'pairs148.json').read_bytes())
    assert [x['id']for x in data]==ids and len(set(ids))==25
    assert sum(x['weight']==48 for x in data)==10
    assert Counter(x['kind']for x in data if x['label']=='save')==dict(release=5,regrasp=2,place=10,prevent=2)
    assert sum(len(e['steps'])for x in data for e in x['cues'])==101
    site.mkdir(exist_ok=True,parents=True)
    page=(here/'viewer148.html').read_text(encoding='utf8')
    assert page.count('__DATA__')==1
    (site/'index.html').write_text(page.replace('__DATA__',json.dumps(data,ensure_ascii=False)),encoding='utf8')
    return data

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('site',type=Path)
    parser.add_argument('--films',type=Path)
    args=parser.parse_args()
    assert make(args.site,args.films)==json.loads((here/'pairs148.json').read_bytes())
