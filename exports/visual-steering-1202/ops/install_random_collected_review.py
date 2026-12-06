"""Install the small, offline-readable sample gallery into the existing local site."""
from pathlib import Path
from pathlib import PurePosixPath
import shutil
import tarfile
import json
import tempfile
from collections import defaultdict

base=Path(__file__).resolve().parents[1];site=Path('E:/robotwin-review-20261204/site-v2');dest=site/'new-samples'
with tarfile.open(base/'private/dec06-sampled-gallery.tar.gz') as archive:
    with archive.extractfile('review.json') as stream:
        samples=json.load(stream)
    if not samples or any(row['status'] not in ('natural_success','recovered') for row in samples):
        raise ValueError('Expected natural successes and successful recoveries in review.json')
    selected={row['name'] for row in samples}
    for item in archive:
        path=PurePosixPath(item.name)
        if not item.isfile() or path.is_absolute() or '..' in path.parts or path.suffix not in ('.html','.json','.webp','.jpg'):
            raise ValueError(item.name)
        if path.as_posix() not in ('index.html','review.json') and path.parts[0] not in selected:
            continue
        file=dest.joinpath(*path.parts);file.parent.mkdir(parents=True,exist_ok=True)
        with archive.extractfile(item) as source,file.open('wb') as out:shutil.copyfileobj(source,out)
shutil.copy2(dest/'review.json',base/'public/random-collected-review-1206.json')
catalog=json.loads((site/'catalog.json').read_bytes())
titles={r['task']:r['title'] for r in catalog}
groups={'expert':{},'natural':defaultdict(list),'recovered':defaultdict(list)}
web=site/'review-data';web.mkdir(exist_ok=True)
def save(name,prefix,data):
    pending=web/(name+'.tmp')
    pending.write_text(prefix+json.dumps(data,ensure_ascii=False,separators=(',',':'))+';\n',encoding='utf8')
    pending.replace(web/(name+'.js'))
for row in catalog:
    task=row['task'];groups['expert'][task]=json.loads((site/'tasks'/(task+'.json')).read_bytes())
for info in samples:
    run=dest/info['name'];episode=json.loads((run/'trajectory.json').read_bytes())
    source={'natural_success':'natural','recovered':'recovered'}[episode['status']]
    groups[source][episode['task']].append(episode)
    link='../../index.html?source='+source+'&amp;task='+episode['task']+'#seed-'+str(episode['seed'])
    (run/'index.html').write_text(f'<!doctype html><meta charset=utf-8><meta http-equiv=refresh content="0; url={link}"><a href="{link}">打开此轨迹</a>',encoding='utf8')
index={}
for source,group in groups.items():
    index[source]=[r for r in catalog if r['task'] in group]
    for task,rows in group.items():
        data=rows if source=='expert' else dict(task=task,title=titles[task],episodes=rows)
        save(source+'-'+task,'window.robotTrajectories['+json.dumps(source+'/'+task)+']=',data)
save('catalog','window.robotCatalog=',index)
(dest/'index.html').write_text('<!doctype html><meta charset=utf-8><meta http-equiv=refresh content="0; url=../index.html?source=natural"><a href="../index.html?source=natural">新采集</a>',encoding='utf8')
shutil.copy2(base/'gallery/local-review.js',site/'app.js')
shutil.copy2(base/'gallery/local-review.html',site/'index.html')
shutil.copy2(base/'public/blocks-ranking-size-100062-4x4.png',site/'blocks-ranking-size-100062-4x4.png')
retired=[*web.glob('failed-*.js'),*dest.glob('natural_failure-*'),dest/'failure-review.json']
retired=[p for p in retired if p.exists()]
if retired:
    archive=Path(tempfile.mkdtemp(prefix='retired-failure-previews-',dir=site.parent))
    for path in retired:
        if path.resolve().parent not in (web.resolve(),dest.resolve()):
            raise ValueError(path)
        shutil.move(str(path),str(archive/path.name))
print(json.dumps({k:dict(tasks=len(g),episodes=sum(len(v['episodes']) if k=='expert' else len(v) for v in g.values())) for k,g in groups.items()}))
