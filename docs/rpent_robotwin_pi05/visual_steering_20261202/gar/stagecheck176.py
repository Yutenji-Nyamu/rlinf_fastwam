"""Install only in the pending GAR174 evaluation tree after the recorded decision regression suite."""
from pathlib import Path
import os,json,sys,hashlib,subprocess,shutil
M=Path(__file__).resolve().parent
G=M.parent
W=G/'handoff174'
O=M/'round176'
def sha(data):return hashlib.sha256(data).hexdigest()
def swap(p,data):
    compile(data,str(p),'exec')
    tmp=p.with_suffix('.176.tmp')
    tmp.write_bytes(data)
    tmp.replace(p)
def run(name,*args):
    out=subprocess.check_output([sys.executable,'-Bu',M/name,*args],cwd=M)
    return json.loads(out)
def main():
    entries=[(G/'eval174ext/verify148.py',M/'verify176.py',O/'original100.py','d6ce80b4d7c5a5fe13a045f39c69e19a48cdbb3a56312da7fbf9341983106d29'),
             (M/'cfg175.py',M/'cfgentry176.py',O/'cfg_before.py','f63fc4e7bb3dda937aeb754a11e7d2a5580434071556d42ade408744dbb16bab')]
    for dst,src,bak,digest in entries:
        assert dst.is_file() and not dst.is_symlink()
        if not bak.exists():
            assert sha(dst.read_bytes())==digest
            shutil.copy2(dst,bak)
        assert sha(bak.read_bytes())==digest
        assert sha(dst.read_bytes())in (digest,sha(src.read_bytes()))
    smoke=run('testmix176.py')
    before=run('verifycases176.py')
    if '--install' not in sys.argv:
        print(json.dumps([before,smoke['checks']]));return
    assert json.loads((W/'running.json').read_bytes())['stage']in ['gar174_fill','gar174_train']
    try:
        for dst,src,_,_ in entries:swap(dst,src.read_bytes())
        after=run('verifycases176.py',entries[0][0])
        assert before==after
        assert run('testmix176.py')==smoke
        assert all(dst.read_bytes()==src.read_bytes()for dst,src,_,_ in entries)
        record=dict(before=before,installed=after,paired=smoke,sha256={src.name:sha(dst.read_bytes())for dst,src,_,_ in entries})
        (O/'install176.json').write_text(json.dumps(record))
        print('passed',after,smoke['checks'])
    except BaseException:
        for dst,_,bak,_ in entries:swap(dst,bak.read_bytes())
        raise
if __name__=='__main__':main()
