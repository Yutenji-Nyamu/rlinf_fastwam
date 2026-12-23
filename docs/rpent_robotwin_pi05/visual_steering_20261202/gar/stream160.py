"""Start publishing whole episodes while the other scenes render, with the original archive schema."""
import sys,os,json,hashlib,zipfile,time,traceback,inspect as sourcecode
from pathlib import Path
import pack159 as bundle
from switch155 import M,G,read,write
from pack159 import TARGET,ROOT,D,FILES,digest,groups
H=G/'handoff160'
FIRST='GAR159-fast-03.zip'
def make_one(name,rows):
    # Use exactly the same file set, ordering and compression as the final publisher.
    src=sourcecode.getsource(bundle.package)
    src=src[src.index('        dst='):src.index("        summary['volumes']")]
    block="def one(name,rows):\n"+src+"        return dst\n"
    env=dict(vars(bundle))
    exec(compile(block,'pack-episode160','exec'),env)
    return env['one'](name,rows)
def publish(name,zip_path,rows):
    p=M
    payload={'starts':116079}
    src=(M/'pub159.py').read_text()
    ctx=dict(globals(),payload=payload,p=p)
    exec(compile(src[src.index('source=(p/'):src.index('for volume_key,')],'part-159','exec'),ctx)
    assert ctx['repo']=='yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221'
    assert name in groups() and zip_path==TARGET/name
    ctx['store_file'](name,zip_path)
    result=read(M/'public159.json')['files'][name]
    assert result['sha256']==digest(zip_path) and result['anonymous']
    print('early volume',name,len(rows),result['bytes'],flush=True)
def run():
    assert ROOT.resolve()==ROOT and ROOT.stat().st_uid==os.getuid()
    TARGET.mkdir(exist_ok=True,mode=0o700)
    assert TARGET.resolve()==TARGET and TARGET.stat().st_uid==os.getuid()
    plan=groups()
    assert FIRST in plan and len(plan)==53
    assert read(H/'attached.json')['selection']==[[32,12]]
    published=0
    deadline=time.time()+6*3600
    while time.time()<deadline:
        if (D/'capture.json').exists() or (G/'handoff159/pub159.py.pid').exists():break
        done={p.parent.name for p in D.glob('*/pass.json')}
        if len(done)>=310:break
        have=read(M/'public159.json')['files'] if (M/'public159.json').exists()else {}
        ready=[k for k,rs in plan.items() if k not in have and all(r['key']in done for r in rs) and rs[0]['style']!='follow']
        if not ready:
            time.sleep(15);continue
        name=FIRST if FIRST in ready else ready[0]
        path=make_one(name,plan[name])
        for attempt in range(3):
            try:
                publish(name,path,plan[name]);break
            except Exception as e:
                print(name,type(e).__name__,attempt,flush=True)
                if attempt==2:return
                time.sleep(10+attempt*30)
        published+=1
        write(H/'early-publish.json',dict(volumes=published,t=time.time(),latest=name,captured=len(done)))
if __name__=='__main__':
    if sys.argv[1]=='start':run()
    else:print('plan',FIRST,len(groups()[FIRST]),flush=True)
