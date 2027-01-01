"""Drain native RPent, run paired checks on both assigned cards, return to the existing 114k handoff."""
import sys,os,time,signal,subprocess,fcntl,json,traceback
from pathlib import Path
import early189 as parent
from early189 import h,idle
W=parent.W;T=h.T
P=T/'prompt192';P.mkdir(exist_ok=True)
G=T/'pure188'
V=T.parent/'astra187/v2'
fresh=V/'learn188'
def mark(label,**kw):
    d=dict(label=label,stamp=time.time(),**kw)
    h.save(P/'phase.json',d);print(time.strftime('%T'),d,flush=True)
def ids(pid):
    p=Path('/proc',str(pid));z=(p/'stat').read_text().split()
    return p.stat().st_uid,z[3],z[21],(p/'cmdline').read_bytes().split(b'\0')[:-1]
def phase(fg,name):
    parent.step=114000;parent.go(fg,name);mark(name)
def run_one(tag,fg):
    assert (W/'trial192.py').is_file() and (G/'hold').is_file()
    assert all(f.with_suffix('.answer').exists()for f in fresh.glob('*.query'))
    if (fresh/'done').exists():(fresh/'done').rename(P/('previous-finish-'+str(time.time_ns())))
    (fresh/'ready').touch()
    try:
        for _ in range(50):
            if (fresh/'pc-pi').is_file() and (fresh/'pc-pi').read_bytes()==b'gar190' and time.time()-(fresh/'pc-pi').stat().st_mtime<=32:break
            time.sleep(1)
        else:raise TimeoutError('reviewer')
        phase(fg,'astra_dev192')
        mark('review',variant=tag)
        out=V/'serial187'/('learn188-dev192-'+tag)
        with (P/(tag+'.log')).open('ab')as log:
            c=subprocess.run([sys.executable,'-Bu',W/'trial192.py','run',tag],cwd=W,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
        idle()
        mark('result',variant=tag,code=c.returncode,rows=len(list(out.glob('*-pi/result.json'))))
        assert c.returncode==0 and (out/'done.json').is_file()
    finally:
        (fresh/'done').touch()
def test_speed(fg):
    if not(P/'bench.ready').exists():return
    phase(fg,'rpent_timing')
    with (P/'speed.log').open('ab')as log:
        c=subprocess.run([sys.executable,'-Bu',W/'speed192.py','run'],cwd=W,stdout=log,stderr=log)
    mark('speed_return',code=c.returncode)
    idle()
def checks(fg):
    idle()
    assert h.owner() and h.read(h.CK/'retention118.json')['latest']==114000
    mark('native_drained',episodes=len(list(G.glob('*/result.json'))))
    run_one('brief',fg)
    test_speed(fg)
    for tag in ['refine','anchor','repeat']:
        if (P/(tag+'.ready')).is_file():run_one(tag,fg)
def main(pid,child):
    who=ids(pid);kid=ids(child)
    assert who[0]==kid[0]==os.getuid() and kid[1]==str(pid)
    assert who[-1][-3:]==[os.fsencode(W/'priority191.py'),b'arm',b'114000']
    assert kid[-1][-2:]==[os.fsencode(W/'native191.py'),b'run']
    fg=h.curr();assert fg['name']=='pi187_astra_native240' and (G/'hold').is_file()
    p=Path('/proc',str(pid));k=Path('/proc',str(child))
    assert (p/'wchan').read_text().strip()=='do_wait' and h.read(T/'mid100/done.json')['physics']==864
    assert (h.P/'stat').read_text().split()[2]=='T'
    if sys.argv[1]=='check':print('checked',pid,child);return
    def resume():
        if p.exists() and ids(pid)==who and (p/'stat').read_text().split()[2]=='T':os.kill(pid,signal.SIGCONT)
    rd,wr=os.pipe();g=os.fork()
    if g==0:
        os.close(wr)
        try:os.read(rd,1)
        finally:resume();os._exit(0)
    os.close(rd)
    try:
        assert ids(pid)==who and ids(child)==kid
        os.kill(pid,signal.SIGSTOP);time.sleep(.25)
        assert (p/'stat').read_text().split()[2]=='T' and ids(pid)==who and h.curr()==fg
        mark('finish_active',remaining=len(list(G.glob('*/result.json'))))
        while k.exists() and (k/'stat').read_text().split()[2]!='Z':
            assert ids(child)==kid
            time.sleep(2)
        assert h.curr()==fg and ids(pid)==who
        checks(fg)
    except BaseException:
        mark('attention',error=traceback.format_exc()[-569:]);raise
    finally:
        try:
            h.save(h.F/'foreground.json',fg)
            h.save(h.Q,dict(h.read(h.Q),**fg))
            mark('return',saved=114000)
        finally:os.close(wr);os.waitpid(g,0)
if __name__=='__main__':
    assert sys.argv[1]in ['check','run'] and __debug__
    with (P/'interlude.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(*map(int,sys.argv[2:]))
