"""Publish only previously authorized small robot sample images to the existing repository."""
import json,subprocess,tarfile
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56');repo=b/'rlinf'
prefix='exports/visual-steering-1202/public/gallery-images/'
def git(*args):return subprocess.check_output(['git',*args],cwd=repo,text=True).strip()
assert git('branch','--show-current')=='codex/visual-steering-sft-20261202'
assert git('remote','get-url','publication')=='git@github.com:Yutenji-Nyamu/rlinf_fastwam.git'
assert not git('diff','--cached','--name-only')
files=[]
with tarfile.open(b/'results/gallery-images-1204.tar.gz') as tf:
 for item in tf:
  assert item.isfile() and item.name.startswith(prefix) and item.name.endswith('.webp')
  p=repo/item.name;assert p.resolve().is_relative_to(repo.resolve())
  p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(tf.extractfile(item).read());files.append(item.name)
git('add','--',*files)
if git('diff','--cached','--name-only'):git('commit','-s','-m','docs: add compact RoboTwin50 label images for inline review')
head=git('rev-parse','HEAD');git('push','publication','HEAD:refs/heads/codex/visual-steering-sft-20261202')
assert git('ls-remote','publication','refs/heads/codex/visual-steering-sft-20261202').split()[0]==head
receipt=dict(commit=head,images=len(files),prefix=prefix,repo='Yutenji-Nyamu/rlinf_fastwam')
(b/'results/published-gallery-images-1204.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
