"""Make an on-demand HTTP version and a single-file offline review from the paired audit."""
import json,base64,math,sys,collections,re
from pathlib import Path
from zipfile import ZipFile
from statistics import median

src=Path(__file__).resolve().parent
inp=Path(sys.argv[1])
site=Path(sys.argv[2])
site.mkdir(parents=True,exist_ok=True)
def read(n):
    f=inp/n
    return json.loads((f if f.is_file() else src/n).read_bytes())
def dump(v):
    return json.dumps(v,separators=(',',':'),ensure_ascii=False).replace('</','<\\/')
patterns={ (int(k)//1000,r['seed'],r['t']):r for k,v in read('patterns146.json').items() for r in v['records']}
tests={(r['step']//1000,r['seed']):r for r in read('replay146.json')}
rows=read('cases146.json')
views=read('view146.json')
notes=dict(line.split('\t',1) for line in (src/'notes146.tsv').read_text(encoding='utf8').splitlines()if line.strip())
assert len(notes)==len(rows)==65
z=ZipFile(inp/'traces146.zip')
goals={v['id']:v['goal']for v in json.loads(z.read('cases.json'))}
objects={'订书机':[572,1214,1323,1097,563],'魔方':[1041,1965,1344],'咖啡盒':[1891,1702,1247],
         '香皂':[871,1490,1692,120,889,1272,1809,733,982,1604],'玩具车':[1856],'面包':[625],
         '牌盒':[8,61,201,857,1242,1681,1895,562,1176],'手机':[1519,1003],'鼠标':[929,1805]}
model={n:k for k,ids in objects.items()for n in ids}
files={}
probes={u['seed']:u['rows']for u in read('compare146.json')}
swaps={z['input']:z['swapped']for z in read('swap146.json')}
for r in rows:
    k=r['id']
    r['object']=model[r['seed']]
    r['note']=notes[k]
    r['goal']=goals[k]
    r['test']=tests.get((r['weight'],r['seed']))
    if r['weight']==48 and r['seed'] in probes:
        seed=r['seed']
        def mid(key,n):
            return median(t[key][n]for t in probes[seed])
        if seed==572:
            r['probe']=[['重新观察，无目标',mid('no',0)],['重新观察，要求全开',mid('same',0)]]
        else:
            r['probe']=[['无引导',mid('no',1)],['原三点',mid('same',1)],['只给张爪',mid('jaw',1)],
                        ['提前',mid('early',0)],['推迟',mid('late',2)],['示范手臂目标',median(swaps['eval-'+str(seed)])]]
    for event in r['events']:
        x=patterns[(r['weight'],r['seed'],event['t'])]
        assert [list(v)for v in sorted((g['slot'],g['offset'])for g in event['goals'])]==x['signature']
        event['support']=[x['starts'],x['draws']]
    for j,m in enumerate(r['modes']):
        f=k+'/'+str(j)+'.mp4'
        data=z.read(f)
        dest=site/f
        dest.parent.mkdir(exist_ok=True)
        if not dest.is_file() or dest.stat().st_size!=len(data):dest.write_bytes(data)
        files[f]=base64.b64encode(data).decode('ascii')
        v=views[k][j]
        m.update(pairs=v['pairs'],fps=v['fps'],file=f,trace=v['trace'])
        assert len(m['trace'])==m['steps']
rows.sort(key=lambda r:list(notes).index(r['id']))
doc=(src/'viewer146.html').read_text(encoding='utf8').replace('__PAIRS__',dump(rows))
scores={w:{} for w in [48,50,45]}
for item in json.loads((src/'results145.json').read_bytes())['matrix']:
    scores[item['step']//1000][item['mode']]=item['failed']
doc=doc.replace('__SCORES__',dump(scores))
(site/'index.html').write_text(doc.replace('__MOVIES__','{}'),encoding='utf8')
(site.parent/'gar146.html').write_text(doc.replace('__MOVIES__',dump(files)),encoding='utf8')
print('ready',len(rows),len(files),(site.parent/'gar146.html').stat().st_size)
