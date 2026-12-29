"""Disable legacy X185 continuation. Keep both 12k files and let the pi final owner take over."""
import hashlib,json,os,sys,time
from pathlib import Path

def sha(src):
    return hashlib.sha256(src).hexdigest()


def put(dest, raw):
    tmp = dest.with_name(dest.name+'.186-tmp')
    tmp.write_bytes(raw)
    tmp.replace(dest)


def read(p):
    return json.loads(p.read_bytes()) if p.is_file() else {}


def redirect(y,check=False):
    h=y.parent
    receipt=read(y/'retired186.json')
    assert receipt['step']==12000 and receipt['replacement']=='x186'
    meta=read(y/'run/latest.json')
    assert meta['step']==12000
    for k in ('step','optimizer'):
        assert (y/f'run/{k}-012000.pt').stat().st_size==meta[k+'_bytes']
    if check:
        return 12000
    mark=y/'request-yield'
    # The existing pi panel owns the first handoff token. After that panel
    # there is no legacy train/eval continuation to run under the second owner.
    for _ in range(120):
        if mark.exists():
            break
        state=read(h/'pi185/panel-state.json')
        if state.get('state') in ('completed','cancelled','error','owner_changed_or_cancelled') or (h/'pi185/production-error.json').exists():
            break
        time.sleep(1)
    if not mark.exists():
        try:
            with mark.open('x') as f:f.write('retired-x185-12000')
        except FileExistsError:pass
    tok=mark.read_text()
    assert tok.startswith(('final185-','retired-x185-'))
    put(y/'run/yielded.json',json.dumps(dict(step=12000,token=tok,time=time.time(),exit=75,retired=True)).encode())
    print('X185 retired; preserved 12000; successor x186',tok)
    raise SystemExit(75)


def install(x):
    b=x.parent/'x185b128'
    h=x.parents[1]/'handoff182'
    y=h/'x185b128'
    backup=h/'x186/before'
    backup.mkdir(exist_ok=True)
    p=b/'retained.py'
    r=b/'released185.json'
    old=p.read_bytes()
    doc=read(r)
    assert sha(old)==doc['retained.py']
    if (y/'retired186.json').is_file():
        assert b'from retire186 import redirect' in old
        return redirect(y,True)
    assert not (y/'request-yield').exists()
    assert read(y/'run/latest.json')['step']==12000
    key=b'def main():\n'
    assert old.count(key)==1
    new=old.replace(key,key+b"""    y=t.RUN.parent
    if (y/'retired186.json').is_file():
        sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'x186'))
        from retire186 import redirect
        return redirect(y)
""")
    compile(new,str(p),'exec')
    for path in [p,r]:
        target=backup/path.name
        if not target.exists():target.write_bytes(path.read_bytes())
        assert target.read_bytes()==path.read_bytes()
    doc['retained.py']=sha(new)
    put(p,new)
    put(r,json.dumps(doc,indent=2).encode())
    put(y/'retired186.json',json.dumps(dict(step=12000,replacement='x186',time=time.time(),
              before=sha(old),after=sha(new))).encode())
    assert redirect(y,True)==12000
    return 12000


if __name__=='__main__':print(install(Path(__file__).resolve().parent))
