"""Create a paginated local HTML gallery, all media local; no hosting/login/CDN."""
import json,shutil,tarfile
from datetime import datetime,timezone,timedelta
from pathlib import Path
B=Path(__file__).resolve().parents[1]
ROOT=Path('E:/robotwin-review-20261204/site-v2');ROOT.mkdir(parents=True,exist_ok=True)
with tarfile.open(ROOT.parent/'local-gallery-v2.tar.gz') as t:
 for m in t:
  target=ROOT/m.name
  assert target.resolve().is_relative_to(ROOT.resolve())
  assert m.isfile() or m.isdir(), 'gallery archive must contain only regular files/directories'
 t.extractall(ROOT)
data=json.loads((ROOT/'gallery.json').read_text(encoding='utf8'))
stamp=datetime.fromtimestamp(data['generated_at'],timezone(timedelta(hours=8))).strftime('%m-%d %H:%M')
(ROOT/'tasks').mkdir(exist_ok=True)
for task in data['tasks']:
 task['snapshot']=stamp
 (ROOT/'tasks'/f"{task['task']}.json").write_text(json.dumps(task,ensure_ascii=False,separators=(',',':')),encoding='utf8')
(ROOT/'catalog.json').write_text(json.dumps([{'task':t['task'],'title':t['title']} for t in data['tasks']],ensure_ascii=False),encoding='utf8')
shutil.copy2(B/'gallery/local-review.html',ROOT/'index.html');shutil.copy2(B/'gallery/local-review.js',ROOT/'app.js')
shutil.copy2(ROOT/'gallery.json',B/'public/gallery-multi-1204.json')
files=[f for f in ROOT.rglob('*') if f.is_file()]
receipt=dict(path=str(ROOT/'index.html'),url='http://127.0.0.1:9045/?task=adjust_bottle',
 tasks=len(data['tasks']),episodes=sum(len(t['episodes']) for t in data['tasks']),
 files=len(files),bytes=sum(p.stat().st_size for p in files),images='all local',snapshot=stamp)
(B/'public/local-gallery-1204.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(receipt,ensure_ascii=False))
