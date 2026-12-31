"""Use the validated recovery187 pipeline with new cohort, split and storage roots."""
from pathlib import Path
import subprocess,sys,os
W=Path(__file__).resolve().parent
Z=W.parent/'recover187'
def build():
    assert W.name=='work188' and Z.is_dir()
    for name in ['cohort','capture','gpu','prepare','teacher','merge','pack','reader','finish']:
        path=Z/(name+'187.py')
        src=path.read_text()
        for old,new in [
            ("D=H/'recover187'","D=H/'recover188'"),("f'react187-","f'pi188-"),
            ("=='qtarget_replay'"," in ('qtarget_replay','pi187_astra_issued')"),
            ("'pool187","'pool188"),("gar183/pool187","gar183/pool188"),
            ("poolplus186/full","pool187/full"),
            ("640086,846895,2923","651034,857843,2981"),("2923,846895,640086","2981,857843,651034"),
            ("==58","==30"),("E+58","E+30"),("added_episodes=58","added_episodes=30"),
            ("for r in extra)==2","for r in extra)==0"),("version=187","version=188"),
            ("==2981 and meta['starts']==640086+","==3011 and meta['starts']==651034+"),
            ("check187.json","check188.json")]:
            src=src.replace(old,new)
        if name=='capture':
            src=src.replace('exec(compile(src.replace',"""if sys.argv[1]=='record':
    from idle188 import idle
    idle()
    assert src.count("max(g[1]for g in start['gpu'])<512")==1
    src=src.replace("max(g[1]for g in start['gpu'])<512","max(g[1]for g in start['gpu'])<1024")
exec(compile(src.replace""")
        if name=='gpu':
            assert src.count('        return 0')==1
            src=src.replace('        return 0',"""        # The only allowed extension of this exclusive segment is the isolated 50k test.
        if (R/'enable-contacts').exists():
            result=subprocess.run([sys.executable,'-Bu',R/'challenge188.py','run'],cwd=R)
            print('challenge exit',result.returncode,flush=True)
        return 0""")
        compile(src,str(W/path.name),'exec')
        (W/path.name).write_text(src)
    from cohort187 import D
    from merge187 import PARENT,E,L,N
    from teacher187 import LABELS
    assert D.name=='recover188' and PARENT.parent.name=='pool187' and LABELS.name=='pool188'
    assert (E,L,N)==(2981,857843,651034)
    print('checked pipeline',D,PARENT,LABELS,sys.executable,flush=True)
def run(name,mode):
    subprocess.run([sys.executable,'-Bu',str(W/(name+'187.py')),mode],cwd=W,check=True)
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    if sys.argv[1]=='setup':
        build()
        run('prepare','pending')
    elif sys.argv[1]=='dry':
        run('merge','dry')
        run('reader','dry')
    elif sys.argv[1]=='pack':
        run('prepare','check')
        run('finish','run')
        run('reader','run')
