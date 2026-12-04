"""Embed the sample data, with pinned public image assets and no network data fetch."""
import copy,json
from pathlib import Path
base=Path(__file__).resolve().parents[1];root=base.parents[1]
data=json.loads((root/'sites/robotwin50-label-review/dist/gallery.json').read_text(encoding='utf8'))
compact={'tasks':[]}
for t in data['tasks']:
 v={k:copy.deepcopy(t[k]) for k in ['task','title','episode','frames','original_instruction','provenance','segments']}
 v['provenance']={k:v['provenance'][k] for k in ['method','source_sha256','evidence_frames'] if k in v['provenance']}
 for s in v['segments']:
  for f in s['samples']:
   for k in ['state14','action14']:f[k]=[round(x,5) for x in f[k]]
 compact['tasks'].append(v)
template=(base/'gallery/inline-review.template.html').read_text(encoding='utf8')
out=base/'public/robotwin-labels.html';out.write_text(template.replace('__GALLERY_DATA__',json.dumps(compact,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')),encoding='utf8')
assert out.stat().st_size<1000000
print(json.dumps({'path':str(out.resolve()),'bytes':out.stat().st_size,'tasks':len(compact['tasks'])}))
