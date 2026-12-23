"""Isolated capture recipe, reusing the validated three-camera renderer and prefix checks."""
import sys,json,hashlib,os,traceback
from pathlib import Path
H=Path(__file__).resolve().parent
DST=H/'frames155'
read=lambda p:json.loads(p.read_bytes())
def items():
    src=H/'style-bank155-final'
    rows=read(src/'manifest.json')
    assert len(rows)==len(set(v['key'] for v in rows))==102
    assert all(v['stable']and v['success'] for v in rows)
    for w in ['fast','careful','lift_high']:
        assert len(set(v['seed'] for v in rows if v['style']==w))==34
    for r in rows:
        assert hashlib.sha256((H/r['path']).read_bytes()).hexdigest()==r['sha256']
    return rows
if __name__=='__main__':
    if sys.argv[1]=='check':
        rows=items()
        print('eligible',len(rows),'starts',len(rows)*40,flush=True)
        sys.exit()
    import capture152 as driver
    driver.OUT=DST
    driver.recipes=items
    driver.__file__=__file__
    if sys.argv[1]=='shoot':
        try:driver.shoot(json.loads(sys.argv[2]))
        except Exception:traceback.print_exc();os._exit(1)
    elif sys.argv[1]=='capture':
        driver.collect(False)
        assert len(list(DST.glob('*.npz')))==len(items())
    else:raise ValueError(sys.argv[1])
