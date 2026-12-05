import json,tarfile
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');root=B/'results/multi-episode-review-1204'
data=json.loads((root/'gallery.json').read_text())
files={name for t in data['tasks'] for e in t['episodes'] for f in e['samples'] for name in f['images'].values()}
archive=B/'results/local-gallery-v2.tar.gz'
with tarfile.open(archive,'w:gz') as tar:
 tar.add(root/'gallery.json',arcname='gallery.json')
 for name in sorted(files):
  assert Path(name).name==name
  tar.add(root/'images'/name,arcname='images/'+name)
 for p in root.glob('overview-*.jpg'):tar.add(p,arcname=p.name)
print(json.dumps(dict(tasks=len(data['tasks']),episodes=sum(len(t['episodes']) for t in data['tasks']),images=len(files),
 reviewed=sum(e.get('visual_review_version')=='stage_source_target_v3' for t in data['tasks'] for e in t['episodes']),bytes=archive.stat().st_size)))
