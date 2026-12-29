"""Repeat isolated measurements once the last native simulator relinquishes 5/6."""
import signal, subprocess, sys, os, time
from dispatch186 import X,Z,N,read,save,proc,guard,execute
T=Z/'turn186'

def select():
    runs=[read(T/f'proof-{i}.json')for i in range(2)]
    assert all(r['checked']==16 for r in runs)
    def extract(tag):
        return [(item['parameter_sha'],[(s['parts'],s['norm'],s['lr'])for s in item['steps']])for item in (r['rows'][tag]for r in runs)]
    def duration(tag):
        return sum(s['seconds'] for s in runs[0]['rows'][tag]['steps'][4:])/12
    original=read(Z/'choice.json')
    save(T/'first-choice.json',original)
    aa=extract('A')==extract('A2')
    ab=extract('A')==extract('B')
    fixed=extract('fixed_A')==extract('fixed_B')
    seconds={k:duration(k) for k in runs[0]['rows']}
    use=fixed and (ab or not aa) and seconds['B']<min(seconds['A'],seconds['A2']) and original['seconds'][1]<original['seconds'][0]
    detail=dict(aa=aa,ab=ab,fixed=fixed,seconds=seconds,loader='prefetch' if use else 'off')
    save(T/'verdict.json',detail)
    print('verdict',detail,flush=True)
    if use:save(Z/'choice.json',dict(original,loader='prefetch',same_cache_control=detail))

def run():
    meta=read(T/'meta.json')
    lease=read(Z/'lease.json')
    phase=read(Z/'current.json')
    parent=meta['parent']
    panel=meta['panel']
    assert phase['pid']==parent and phase['worker']==panel and phase['phase']=='native-continuation'
    guard(lease)
    cpu=proc(parent,X/'dispatch186.py',1)
    evalproc=proc(panel,X/'continue186.py',parent)
    assert evalproc.stat().st_ino==meta['inode'] and (cpu/'wchan').read_text().strip()=='do_wait'
    inode=cpu.stat().st_ino
    # An independent timeout releases this CPU waiter even if our SSH client dies.
    timer=subprocess.Popen([sys.executable,'-c',
        "import os,signal,sys,time;time.sleep(3000);p=int(sys.argv[1]);assert os.stat('/proc/'+str(p)).st_ino==int(sys.argv[2]);os.kill(p,signal.SIGCONT)",
        str(parent),str(inode)],start_new_session=True)
    try:
        assert cpu.stat().st_ino==inode
        os.kill(parent,signal.SIGSTOP)
        time.sleep(.25)
        assert 'T (stopped)' in (cpu/'status').read_text()
        end=time.monotonic()+2450
        while 'Z (zombie)' not in (evalproc/'status').read_text():
            assert time.monotonic()<end and evalproc.stat().st_ino==meta['inode']
            time.sleep(1)
        assert read(N/'done.json')['rollouts']==240
        assert 'T (stopped)' in (cpu/'status').read_text()
        execute(lease,'sametable',[X/'proof186.py'])
        select()
    finally:
        if read(Z/'current.json').get('pid')==os.getpid():save(Z/'current.json',phase)
        assert cpu.stat().st_ino==inode
        os.kill(parent,signal.SIGCONT)
        timer.terminate()
        timer.wait()

if __name__=='__main__':run()
