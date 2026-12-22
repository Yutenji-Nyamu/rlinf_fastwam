"""Derive the index and cross-check all paired outcome labels against the 19 groups."""
from pathlib import Path
from collections import Counter
import json
import sys

src=Path(__file__).parent
rows=json.loads(Path(sys.argv[1]).read_bytes())
r=json.loads((src/'results145.json').read_bytes())
match={o['id']:o for o in rows}
notes=dict(l.split('\t',1)for l in (src/'notes146.tsv').read_text(encoding='utf8').splitlines()if l)
assert match.keys()==notes.keys()
failed={(m['step']//1000,m['mode']):set(m['failed'])for m in r['matrix']}
recs=set(r['old_recovery']+r['new_recovery'])
table={'save':'救回','loss':'新增失败','same':'两路成功','failed':'给点仍失败','miss':'只复查未给点，仍失败'}
routes={'regrasp':'重抓','place':'放置纠偏','prevent':'防推','reaxis':'换抓轴','release':'松爪','none':'未给点'}
lines=['# 65 次逐局核对','',
       '[返回索引](93_milestone146.md) · [分组与对照实验](94_cases146.md) · [对应的全部评测](92_results145.md)','',
       '以同一权重、同一初景进行对照。成功列写达标步数，× 表示到 700 步未成功。起点列为首次给点前已执行的步数，无给点时以括号标首个复查时刻。末列按初景是否出现在 58 条恢复示教中标注。不同权重的轨迹独立计数。','']
for w in [48,50,45]:
    assert failed[w,'guided-k0']-failed[w,'reactive']=={v['seed']for v in rows if v['weight']==w and v['label']=='save'}
    assert failed[w,'reactive']-failed[w,'guided-k0']=={v['seed']for v in rows if v['weight']==w and v['label']=='loss'}
for key,title in table.items():
    subset=[v for v in notes if match[v]['label']==key]
    lines+=['## '+title+' · '+str(len(subset)),'','|权重 · 初景|起点|首类 × 总次数|自主|反应式|四点|观察|恢复池同景|','|---|---:|---|---:|---:|---:|---|---|']
    for case in subset:
        v=match[case]
        for k,m in zip(['guided-k0','reactive','guided-k4'],v['modes']):
            assert (v['seed']not in failed[v['weight'],k])==m['ok']
        e=v['events']
        if e:assert v['common']==v['focus']==e[0]['t']
        else:assert v['common']==700
        steps=[str(m['steps']) if m['ok'] else '×' for m in v['modes']]
        lines+=['|'+'|'.join([case.replace('-','k · '),str(v['focus']) if e else f"({v['focus']})",
            (routes[e[0]['route']]+' × '+str(len(e)))if e else '未给点',*steps,notes[case],
            '新增' if v['seed']in r['new_recovery']else '旧池'if v['seed']in recs else '无'])+'|']
    lines+=['']
print(Counter((x['events'][0]['route'],x['label'])for x in rows if x['events']))
(src/'96_episodes146.md').write_text('\n'.join(lines),encoding='utf8')
