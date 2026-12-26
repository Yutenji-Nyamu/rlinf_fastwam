"""Public GAR style matrix. Preserve only completed test episodes and portable metadata."""
import re,os,time,sys,json,io,zipfile,fcntl
from pathlib import Path
p=here=Path(__file__).resolve().parent
lock=(p/'ship180.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
source=(p.parent/'bank149b.py').read_text()
__file__=str(here.parent/'ship163b.py')
exec(compile(source[:source.index('store=p.parent/')],'existing-public-drawer','exec'))
p=here=Path(__file__).resolve().parent/'round180hub'
assert repo=='yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221'
read=lambda f:json.loads(f.read_bytes())
memo=p/'archived180.json'
receipt=read(memo)if memo.exists()else dict(repo=repo,version='evaluation/gar174-dec26',files={},groups={})
exec(compile(source[source.index('def store_file('):source.index('groups=[[]]')].replace('gar/149/','evaluation/gar174-dec26/').replace('GAR 149 training','GAR 180 follow and style evaluation').replace('PUBLIC149','PUBLIC180'),'checked-uploads','exec'))
dst=Path('/data2')/Path.home().name/'gar180-eval'
assert dst.resolve()==dst
for i in range(2160):
 note=p/'packed180.json'
 if note.is_file():
    info=read(note)
    for bundle_name,row in info['rows'].items():
        assert re.fullmatch(r'gar174-[A-Za-z0-9_.-]+\.zip',bundle_name)
        if bundle_name in receipt['files']:
            assert receipt['files'][bundle_name]['sha256']==row['sha256']
            continue
        f=dst/bundle_name
        assert f.resolve()==f and f.stat().st_size==row['bytes'] and digest(f)==row['sha256']
        receipt['groups'][bundle_name]=row
        store_file(bundle_name,f)
    if info.get('done') and len(info['rows'])==12 and info['rows'].keys()<=receipt['files'].keys():
        for bundle_name in ['gar174-follow-cfg.zip','groups.json','README.md']:
            if bundle_name not in receipt['files']:store_file(bundle_name,dst/bundle_name)
        print('verified',len(receipt['files']),flush=True)
        break
 time.sleep(10)
else:raise TimeoutError('No completion')
