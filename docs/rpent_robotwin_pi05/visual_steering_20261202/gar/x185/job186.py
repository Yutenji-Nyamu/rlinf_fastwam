"""Exclusive handoff from the native X panel. Compare B256 loaders before formal X186."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from dispatch186 import guard, read, save, s, Z, X, N


def compare(a,b):
    def speed(p):
        rows=p['ranks'][0]['steps']
        assert len(rows)==16 and p['batch']==256 and p['passed']
        return (rows[-1]['elapsed']-rows[3]['elapsed'])/12
    ta,tb=map(speed,(a,b))
    def result(p):
        return (p['base'],p['draws'],p['micro'],p['accumulation'],
                [(r['parameter_sha'],[(k['parts'],k['norm'],k['lr']) for k in r['steps']]) for r in p['ranks']])
    same=result(a)==result(b)
    return dict(loader='prefetch' if same and tb<ta else 'off',same=same,
                seconds=[ta,tb],window_s=[256/ta,256/tb],micro=[a['micro'],b['micro']],
                peak=[[max(k['peak_GiB'] for k in r['steps']) for r in p['ranks']] for p in (a,b)])


def log(stage,**kw):
    doc=dict(stage=stage,time=time.time(),local=time.strftime('%m-%d %H:%M:%S'),**kw)
    save(Z/'job.json',doc)
    print(doc,flush=True)


def run(mode,loader):
    lease=read(Z/'lease.json')
    tag=mode+'-'+loader
    tries=0
    while True:
        guard(lease)
        s.idle()
        log(mode,loader=loader,attempt=tries+1)
        env=dict(os.environ,X185_LOADER=loader)
        with (Z/(tag+'.log')).open('ab') as f:
            offset=f.tell()
            task=subprocess.Popen([sys.executable,'-Bu',X/'train185.py',mode],env=env,
                                 cwd=X,stdout=f,stderr=f,stdin=subprocess.DEVNULL)
            while task.poll() is None:
                if mode=='probe':
                    gpu=subprocess.run(['nvidia-smi','-i','5,6','--query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw',
                        '--format=csv,noheader,nounits'],capture_output=True,text=True)
                    with (Z/(tag+'.csv')).open('a') as rows:rows.write(gpu.stdout)
                time.sleep(1 if mode=='probe' else 5)
        if task.returncode==0:
            if mode=='probe':
                doc=read(Z/'probe.json')
                save(Z/(tag+'.json'),doc)
                return doc
            assert read(Z/'run/done.json')['step']==30000
            return
        with (Z/(tag+'.log')).open('rb') as f:
            f.seek(max(offset,f.seek(0,2)-24000))
            detail=f.read().decode(errors='replace')
        if not s.transient(task.returncode,detail) or task.returncode==75 or 'CAPACITY_EXHAUSTED' in detail:
            raise RuntimeError((mode,task.returncode,detail[-1100:]))
        tries+=1
        log('retry',mode=mode,attempt=tries)
        time.sleep(min(300,15*tries))


def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='5,6'
    assert read(N/'done.json')['rollouts']==240
    assert read(Z/'prepared.json')['windows']==7680000
    assert not (Z/'request-yield').exists()
    score=Z/'choice.json'
    if not score.is_file():
        a=run('probe','off')
        try:
            b=run('probe','prefetch')
            choice=compare(a,b)
        except RuntimeError as e:
            s.idle()
            choice=dict(loader='off',reason=str(e)[-800:])
        if choice['loader']=='off':
            save(Z/'probe.json',a)
        save(score,choice)
    choice=read(score)
    log('loader-selected',**choice)
    if not (Z/'run/done.json').exists():
        run('train',choice['loader'])
    from eval185 import evaluate
    attempt=0
    while True:
        guard(read(Z/'lease.json'))
        log('evaluation',attempt=attempt+1)
        try:
            result=evaluate()
            break
        except Exception as exc:
            if not s.transient(1,str(exc)):raise
            attempt+=1
            time.sleep(min(300,30*attempt))
    log('completed',rollouts=result['rollouts'],follow=result['outputs'])


if __name__=='__main__':main()
