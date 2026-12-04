"""Build the in-chat review with small embedded metadata and pinned sample images."""
import copy,json
from pathlib import Path
B=Path(__file__).resolve().parents[1]
data=json.loads((B/'public/gallery-multi-1204.json').read_text(encoding='utf8'))
out={'snapshot_label':'12月4日真实标注快照，质量复查继续','tasks':[]}
for t in data['tasks']:
    v={k:copy.deepcopy(t[k]) for k in ['task','title','episodes']}
    for e in v['episodes']:
        for k in ['label_sha256','annotation_method']:e.pop(k,None)
        for s in e['segments']:
            for k in list(s):
                if k not in ['start_frame','end_frame','instruction','semantic_phase','verified_events','operation_points']:s.pop(k)
            s.setdefault('operation_points',[])
    out['tasks'].append(v)
receipt=json.loads((B/'public/published-multi-review-1204.json').read_text())
template=(B/'gallery/multi-review.template.html').read_text(encoding='utf8')
html=template.replace('__IMAGE_COMMIT__',receipt['commit']).replace('__GALLERY_DATA__',json.dumps(out,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
p=B/'public/robotwin-multi-episode-review.html';p.write_text(html,encoding='utf8')
assert p.stat().st_size<1_000_000
print(json.dumps({'path':str(p.resolve()),'bytes':p.stat().st_size,'tasks':len(out['tasks'])}))
