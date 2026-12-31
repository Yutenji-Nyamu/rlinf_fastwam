"""Arm a second identical midterm on a live pi187 controller. No concurrent GPU activity."""
import midwatch187 as h
from midwatch187 import read,save,Q,T,R,F,P,PID,CK,os,sys,time,fcntl,subprocess,traceback
MID=T/'mid100'
H=T.parent
S=H/'astra187/v2/round10pi'
EXIT='multi181 fallback only'
def pulse():
    f=S/'pc-pi'
    return f.is_file() and time.time()-f.stat().st_mtime<180
def pending():
    return (MID/'local-ready.json').exists() and not (MID/'done.json').exists()
def eligible(fg,saved,part=23,end=100000):
    return fg['name']=='pi187_train' and fg['phase']=='run' and fg['part']==part and fg['at']<=end-500 and fg['to']==end and saved==end-500
def lines(which):
    front=['pi187 continuation to 100000','pi187 100k 864 + follow48 (defer only Astra if offline)',
           'pi187 resume to 125000; decide extension after 100k']
    if which==2 and pending():front[2]+='; Astra100 pending until online at next segment end'
    return front[which:]+[s for s in h.schedules()[3:] if not s.startswith('hold ')]
def publish(active):
    h.publish(active)
    save(T/'queued.json',dict(read(T/'queued.json'),plan='mid100-budget10'))
def state(name,**data):
    save(MID/'dispatch.json',dict(at=time.time(),state=name,owner=PID,pid=os.getpid(),**data))
def archive():
    a=read(T/'queued.json')
    assert a['order']==read(F/'priority.json')['schedule']==read(Q)['order']
    hist=H/'astra187/v2/serial187/phase.json'
    folder=T/'archive-X186'
    folder.mkdir(exist_ok=True)
    if not (folder/'retired.json').exists():
        x=[s for s in a['order']if 'X186'in s]
        phase=read(hist)
        assert len(x)==2 and len(phase['remainder'])==116
        save(folder/'retired.json',dict(at=time.time(),before=a,retired=x,legacy=phase,run=False))
    assert read(folder/'retired.json')['legacy']['counts']['x']==[90,124]
def trim():
    # Older front187 may publish stale descriptive lines on phase change.
    for f,k in ((T/'queued.json','order'),(F/'priority.json','schedule'),(Q,'order')):
        z=read(f)
        arr=z.get(k,[])
        if not arr or arr[-1]!=EXIT or (f!=F/'priority.json' and z.get('pid')!=PID):continue
        if not any(x.startswith('hold ') and 'X186' in x for x in arr):continue
        z[k]=[x for x in arr if not (x.startswith('hold ') and 'X186' in x)]
        if f==T/'queued.json':z['state']=z[k][0]
        before=read(f)
        if before.get(k)==arr:save(f,z)
def run_panel(fg):
    publish(lines(1))
    state('exclusive_mid100')
    tag=dict(fg,name='pi187_mid100',phase='eval',at=100000,time=time.time())
    save(F/'foreground.json',tag)
    save(Q,dict(read(Q),**tag,stage='gar182_pi187_mid100'))
    with (MID/'evaluation.log').open('ab')as f:
        subprocess.run([sys.executable,'-Bu',R/'mid100.py','run'],cwd=R,stdout=f,stderr=f,check=True)
    assert read(MID/'local-ready.json')['physics']==624
    if not pending():assert read(MID/'done.json')['physics']==864
    state('deferred_astra' if pending() else 'return_after_panel')
def test():
    fg=h.curr()
    assert read(Q)['order']==read(T/'queued.json')['order']==read(F/'priority.json')['schedule']
    assert read(T/'joint185/draws64.json')['edges'][23:26]==[96000,100000,104000]
    x=dict(fg,phase='run',part=23,at=96000,to=100000)
    assert [s for s in range(0,125001,500)if eligible(x,s)]==[99500]
    assert not eligible(dict(x,phase='fill'),99500)
    assert lines(0)[-1]==EXIT and not any('X186'in i for i in lines(0))
    print('front',PID,fg['phase'],'pulse',pulse(),'mid100 test OK')
def watch():
    test()
    MID.mkdir(exist_ok=True)
    assert read(CK/'retention118.json')['latest']<100000
    archive()
    publish(lines(0))
    previous=None
    while h.owner():
        fg=h.curr()
        part=fg.get('part',-1)
        if fg['name']!='pi187_train' or part>28:
            trim()
        if fg['name']=='pi187_train' and 0<=part<29 and part!=previous:
            step=read(CK/'retention118.json')['latest']
            end=fg['to']
            if part<23:state('armed',saved=step,part=part)
            if (part==23 or (part>23 and pending() and pulse())) and eligible(fg,step,part,end):
                h.exclusive_step(end,lambda j,k:eligible(j,k,part,end),run_panel,state,lambda:publish(lines(2)))
                previous=part
                state('deferred_astra' if pending() else 'panel_returned',part=part)
        time.sleep(12)
if __name__=='__main__':
    if sys.argv[1:]==['check']:test()
    else:
        assert sys.argv[1:]==['arm'] and __debug__
        with (R/'mid100.lock').open('a+')as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:watch()
            except BaseException:
                state('check_owner' if not P.exists() else 'needs_review',error=traceback.format_exc()[-900:])
                raise
