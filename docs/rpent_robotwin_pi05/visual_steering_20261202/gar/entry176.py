"""Check actual staged imports for both pending evaluation launchers without a simulator or GPU."""
from pathlib import Path
import importlib,os,sys,json,subprocess,tempfile
from unittest.mock import patch
M=Path(__file__).resolve().parent
if __name__=='__main__':
    if len(sys.argv)==1:
        for ep in ['eval174','eval175']:
            subprocess.run([sys.executable,'-Bu',__file__,ep],check=True)
        raise SystemExit
    entry=importlib.import_module(sys.argv[1])
    sys.path.insert(0,str(entry.D))
    import eval142
    original=eval142.bind
    class Staged(Exception):pass
    with tempfile.TemporaryDirectory(dir=M/'round176')as tmp:
        work=Path(tmp)
        (work/'episode').mkdir()
        def bind(ops):
            a,group=original(ops)
            def stage_only(*args,**kw):
                a.stage(work/'episode',6)
                raise Staged()
            a.candidate=stage_only
            return a,group
        with patch.object(eval142,'bind',bind):
            try:entry.run(work/'tmp',[work/f'global_step_{k}'for k in (100000,93000,90000)],False)
            except Staged:pass
        source=(work/'episode/episode119.py').read_text()
        assert "from verify148 import Controller" in source and 'self.gar119.channel=6' in source
        assert source.index(str(entry.D))<source.index("from verify148 import Controller")
        code="import sys;sys.path.insert(0,"+repr(str(entry.D))+");import verify148 as v;print(v.Controller.horizon,v.__file__)"
        lines=subprocess.check_output([sys.executable,'-B','-c',code],cwd=work/'episode',text=True)
        assert lines.strip()=='100 '+str(entry.D/'verify148.py')
        print(sys.argv[1],'staged 100',flush=True)
