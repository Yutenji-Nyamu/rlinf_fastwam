"""Publish compact, already-authorized sample frames to the existing public repository."""
import json,shutil,subprocess,tarfile
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');repo=B/'rlinf'
source=B/'results/multi-episode-review-1204';prefix='exports/visual-steering-1202/public/gallery-multi-images/'
def git(*args):return subprocess.check_output(['git',*args],cwd=repo,text=True,stderr=subprocess.STDOUT).strip()
assert git('branch','--show-current')=='codex/visual-steering-sft-20261202'
assert git('remote','get-url','publication')=='git@github.com:Yutenji-Nyamu/rlinf_fastwam.git'
assert not git('diff','--cached','--name-only')
data=json.loads((source/'gallery.json').read_text());files={name for t in data['tasks'] for e in t['episodes'] for f in e['samples'] for name in f['images'].values()}
size=0;dest=repo/prefix;dest.mkdir(parents=True,exist_ok=True)
for name in sorted(files):
    assert Path(name).name==name and name.endswith('.webp')
    p=source/'images'/name;size+=p.stat().st_size;shutil.copy2(p,dest/name)
assert size<40_000_000
git('add','--',*[prefix+name for name in sorted(files)])
git('diff','--cached','--check')
if git('diff','--cached','--name-only'):git('commit','-s','-m','docs: show three diverse RoboTwin episodes per task')
head=git('rev-parse','HEAD');git('push','publication','HEAD:refs/heads/codex/visual-steering-sft-20261202')
assert git('ls-remote','publication','refs/heads/codex/visual-steering-sft-20261202').split()[0]==head
receipt=dict(commit=head,images=len(files),bytes=size,prefix=prefix,repo='Yutenji-Nyamu/rlinf_fastwam')
(B/'results/published-multi-review-1204.json').write_text(json.dumps(receipt,indent=2))
with tarfile.open(B/'results/review-overviews-1204.tar.gz','w:gz') as tf:
    for p in sorted(source.glob('overview-*.jpg')):tf.add(p,arcname=p.name)
print(json.dumps(receipt))
