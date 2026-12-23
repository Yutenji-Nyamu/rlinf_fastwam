from pathlib import Path
import os,subprocess,time,sys
from switch155 import G,M,B,write,read
from run152 import ENV,PY,JOBS
from arm159 import arm
def launch():
    from gate157 import T
    import handoff158
    arm('verify')
    a=M/'gate157.py'
    src=a.read_text()
    h=G/'handoff160'
    h.mkdir(exist_ok=True)
    assert not (h/'saved.json').exists()
    point="if __name__=='__main__':arm()"
    assert point in src and not (h/'gate157.before').exists()
    ext=src.split(point)[0].replace("G/'handoff157'","G/'handoff160'").replace("M/'resume152.py',M/'run152.py',T","M/'resume157.py',M/'gate157.py'")
    ext=ext[:ext.index('def bench():')]+"""def bench():
    from handoff158 import idle
    idle()
    stage('trial160',step=read(H/'saved.json')['step'],cards_for_test=[5,6])
    for _ in range(90):
        if (M/'pilot160.py').exists():break
        time.sleep(1)
    subprocess.run([PY,'-Bu',M/'pilot160.py','run'],env=ENV,cwd=B,check=True)
"""+ext[ext.index('def return_queue():'):]
    ext=ext.replace("    subprocess.run([PY,'-Bu',M/'bench157.py','dry'],cwd=B,env=ENV,check=True)","    from arm159 import arm as verify_owner\n    verify_owner('verify')")
    ext=ext.replace("if sys.argv[1]!='start':return","if sys.argv[1]!='start160':return")
    ext=ext.replace("    k=read(J/'retention118.json')['latest']+500","    k=read(J/'retention118.json')['latest']+500")
    compile(ext,'take160.py','exec')
    assert "M/'resume157.py',M/'gate157.py'"in ext and "G/'handoff160'"in ext
    write(M/'take160.py',ext)
    write(h/'gate157.before',src)
    new=src.replace(point,"""if __name__=='__main__':
    if sys.argv[1]=='start160':
        import take160
        take160.arm()
    else:arm()""")
    compile(new,'gate157.py','exec')
    write(a,new)
    os.execve(PY,[str(PY),'-Bu',str(a),'start160'],dict(ENV,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(B/'ops')))
if __name__=='__main__':launch()
