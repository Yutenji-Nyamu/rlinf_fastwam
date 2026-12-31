"""One-time handoff at the existing 46k-50k segment end. Never signal a trainer or its process group."""
from pathlib import Path
import signal,os,time,fcntl,json,sys,subprocess,traceback,hashlib
R=Path(__file__).resolve().parent;F=R.parent/'five182';T=R.parents[1]/'handoff182/pi187'
MID=T/'mid50'
CK=Path('/data')/Path.home().name/'models/cabinet-clean-192/gar187-five'
D=T.parents[1]/'main187-joint-64-12'
PID=536304;INO=2047509009
P=Path('/proc',str(PID));Q=R.parents[3]/'queue.json'
read=lambda p:json.loads(p.read_bytes())
def save(f,r):
    tmp=f.with_suffix('.new-'+str(os.getpid()))
    tmp.write_text(json.dumps(r,indent=1));tmp.replace(f)
def owner():
    return (P.stat().st_uid==os.getuid() and P.stat().st_ino==INO and
            (P/'cmdline').read_bytes().split(b'\0')[-3:-1]==[os.fsencode(R/'front187.py'),b'first'] and
            int((F/'run182.pid').read_text())==PID)
def curr():
    assert owner()
    fg=read(F/'foreground.json')
    assert fg['pid']==PID
    return fg
def publish(lines):
    a=read(F/'priority.json');q=read(Q);b=read(T/'queued.json')
    assert owner() and q['pid']==b['pid']==PID and q['cards']==[5,6]
    assert q['order']==a['schedule']==b['order']
    save(T/'queued.json',dict(b,state=lines[0],order=lines,plan='mid50-budget10'))
    save(F/'priority.json',dict(a,schedule=lines))
    save(Q,dict(q,order=lines))
def schedules():
    return [
       'pi187 B64 pool2981 through segment 12 end 50000',
       'pi187 50000 budget10: Astra 240, pure 240, functions 240, styles +144 and follow 48',
       'pi187 resume to 125000 (no 100k panel)',
       'pi187 three candidates reactive 720 + full follow; winner pure 240 + styles 720',
       'pi187 winner Astra 240 budget10, paired report',
       'pi182 180k Astra 240 budget10 + pure 240 + 144 style, paired report',
       'pure Astra 5x48 native RPent; no GAR, task mean calls and paired scores',
       'hold X186 50k new budget10 suite; old onepass 124 isolated',
       'hold legacy X186 regressions, no fast controller','remaining eligible queue','multi181 fallback only']
def boundary(fg,step):
    return (fg['name']=='pi187_train' and fg['phase']=='run' and fg['part']==11 and
           fg['at']<=49500 and fg['to']==50000 and step==49500)
def waiting():
    z=Path('/proc',(T/'production-child.pid').read_text().strip())
    assert z.stat().st_uid==os.getuid() and int((z/'stat').read_text().split()[3])==PID
    assert (z/'cmdline').read_bytes().split(b'\0')[-3:-1]==[os.fsencode(D/'train142.py'),b'run']
    assert (P/'wchan').read_text().strip()=='do_wait' and (P/'stat').read_text().split()[2]=='S'
    return z
def state(name,**kv):
    save(MID/'dispatch.json',dict(time=time.time(),state=name,pid=os.getpid(),owner=PID,**kv))
def release():
    if owner() and (P/'stat').read_text().split()[2]=='T':os.kill(PID,signal.SIGCONT)
def exclusive_step(step, eligible, panel, notify, after):
    fg=curr()
    assert eligible(fg,read(CK/'retention118.json')['latest'])
    z=waiting()
    # Parent owns a RAM lease and is waiting for a separate child. That child finishes normally.
    rd,wr=os.pipe()
    guard=os.fork()
    if not guard:
        os.close(wr)
        try:os.read(rd,1)
        finally:
            try:release()
            finally:os._exit(0)
    os.close(rd)
    try:
        assert owner() and waiting()==z
        assert z.exists()
        os.kill(PID,signal.SIGSTOP)
        time.sleep(.2)
        assert owner() and (P/'stat').read_text().split()[2]=='T'
        notify('waiting_for_normal_segment_exit',child=int(z.name))
        while (z/'stat').read_text().split()[2]!='Z':time.sleep(3)
        assert int((z/'stat').read_text().split()[51])==0
        assert read(CK/'retention118.json')['latest']==step
        assert all(read(CK/f'train143-{i}.json')['step']==step for i in (0,1))
        assert read(CK/f'checkpoints/global_step_{step}/size_complete.json')['step']==step
        assert curr()==fg and not any(F.glob('hold.*')) and not (F/'pause').exists()
        panel(fg)
    finally:
        try:
            if owner():
                save(F/'foreground.json',fg)
                after()
                save(Q,dict(read(Q),**fg,stage='gar182_pi187_train'))
        finally:
            release();os.close(wr);os.waitpid(guard,0)
def handoff():
    def panel(fg):
        publish(schedules()[1:])
        state('exclusive_mid50')
        stage=dict(fg,name='pi187_mid50',phase='eval',at=50000,time=time.time())
        save(F/'foreground.json',stage)
        save(Q,dict(read(Q),**stage,stage='gar182_pi187_mid50'))
        with (MID/'evaluation.log').open('ab')as log:
            subprocess.run([sys.executable,'-Bu',R/'mid187.py','run'],cwd=R,stdout=log,stderr=log,check=True)
        assert read(MID/'done.json')['physics']==864
        state('return_after_panel')
    exclusive_step(50000,boundary,panel,state,lambda:publish(schedules()[2:]))
def check():
    fg=curr()
    assert read(Q)['order']==read(T/'queued.json')['order']==read(F/'priority.json')['schedule']
    assert read(T/'joint185/draws64.json')['edges'][11:14]==[46000,50000,54000]
    mock=dict(fg,phase='run',part=11,at=46000,to=50000)
    assert [s for s in range(0,125001,500)if boundary(mock,s)]==[49500]
    assert not boundary(dict(mock,phase='fill'),49500)
    assert not boundary(dict(mock,part=10),49500)
    print(fg,read(CK/'retention118.json')['latest'],waiting() if fg['phase']=='run'else '',Q)
def main():
    with (R/'mid50.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check()
        if sys.argv[1:]!=['arm']:return
        MID.mkdir(exist_ok=True)
        assert not (MID/'done.json').exists()
        assert read(CK/'retention118.json')['latest']<50000
        publish(schedules())
        while True:
            fg=curr()
            saved=read(CK/'retention118.json')['latest']
            assert saved<50000
            if boundary(fg,saved):break
            state('armed',saved=saved,part=fg['part'])
            time.sleep(12)
        try:handoff()
        except BaseException:
            state('needs_review',error=traceback.format_exc()[-1200:])
            raise
        while curr().get('part',11)<=11:time.sleep(5)
        state('training_resumed',part=curr()['part'])
if __name__=='__main__':main()
