"""Prepublish manifest, follow and tail volumes while the main job checks bytes anonymously."""
import re,os,time,sys,json,io,zipfile,fcntl
from pathlib import Path
p=here=Path(__file__).resolve().parent
lock=(p/'ahead180.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
source=(p.parent/'bank149b.py').read_text()
__file__=str(here.parent/'ship163b.py')
exec(compile(source[:source.index('store=p.parent/')],'existing-public-drawer','exec'))
p=here=Path(__file__).resolve().parent/'round180hub'
assert repo=='yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221'
read=lambda f:json.loads(f.read_bytes())
memo=p/'archived180.json'
dst=Path('/data2')/Path.home().name/'gar180-eval'
assert dst.resolve()==dst

assert dst.stat().st_uid==os.getuid()
data=read(p/'packed180.json')
version=data['version']
assert version=='evaluation/gar174-dec26' and data['done']
assert len(data['rows'])==12
def add(key):
    assert '/' not in key and key in {*data['rows'],'README.md','groups.json','gar174-follow-cfg.zip'}
    f=dst/key
    assert f.is_file()and f.resolve()==f
    sha=digest(f)
    if key in data['rows']:assert data['rows'][key]['sha256']==sha
    if key==data['follow']['name']:assert data['follow']['sha256']==sha
    if key=='groups.json':assert read(f)=={k:v for k,v in data.items()if k!='done'}
    if key=='README.md':assert 'GAR 174' in f.read_text() and not re.search(rb'/(data2?|home)/',f.read_bytes())
    path=version+'/'+key
    def publish():
        status=tree()
        if path not in status:
            api.upload_file(repo_id=repo,repo_type='dataset',path_or_fileobj=str(f),path_in_repo=path,commit_message='GAR 174 H100 evaluation '+key)
            status=tree()
        assert status[path]['Size']==f.stat().st_size and (not status[path].get('Sha256') or status[path]['Sha256']==sha)
    retry(publish)
    print(time.ctime(),'PUBLISHED',key,flush=True)
for key in ['README.md','groups.json','gar174-follow-cfg.zip']:
    add(key)
# Keep at least one untouched volume between the two independent jobs.
for key in reversed(list(data['rows'])):
    checked=read(memo)['files'] if memo.is_file()else {}
    if list(data['rows']).index(key) < len(checked)+2:break
    add(key)
