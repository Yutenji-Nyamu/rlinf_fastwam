"""Performance A/Bs for a free SZ1 5/6 window. No formal directory is a destination."""
from pathlib import Path
import os,json,signal,sys,subprocess,time,traceback
from concurrent.futures import ThreadPoolExecutor
from sim_live79 import ROOT,B,AP,OPS,gpu_env,setting,q

def experiment(card,name):
    # The command, output and GPU binding are resolved before any child is started.
    assert card in (5,6)
    g=gpu_env(card)
    py=setting('--pi05-python')
    dst=ROOT/name
    env={**os.environ,'SIM_TWIN_TASK':'put_object_cabinet','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
         'MKL_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':str(card),'PYTHONPATH':str(OPS)}
    if name==f'prospective90-{card}':
        return [q.PY,'-Bu',OPS/'sim_screen90.py','predict',dst,str(card)],env
    if name.startswith('timing'):
        mode='fresh'if 'fresh'in name else'swap'
        return [AP,'-Bu',OPS/'sim_timings82.py',dst,ROOT/'survey79',mode,'4','0','281','53','234'],g
    if name.startswith('closed'):
        return [py,'-Bu',OPS/'sim_closed86.py',dst,'cuda'],g
    if name.startswith('gbuffer'):
        return [py,'-Bu',OPS/'sim_gbuffer85.py',dst,'180'],g
    if name.startswith('width'):
        return [py,'-Bu',OPS/'sim_width84.py',dst],g
    if name.startswith('tg'):
        return [q.PY,'-Bu',OPS/'sim_live79.py','tg',dst,str(card),'4'],env
    if name.startswith(('native','central')):
        backend,which=name.split('-')[:2]
        base,variant={'recenter':(44500,30000),'regrasp':(46500,35000)}[which]
        return [q.PY,'-Bu',OPS/'sim_screen81.py',dst,str(card),backend,
                f'fixed73-{which}-{base}',f'fixed73-{which}-{variant}',which],env
    raise ValueError(name)


def execute(card,name,finish):
    cmd,env=experiment(card,name)
    assert not (ROOT/name).exists()
    assert int(env['CUDA_VISIBLE_DEVICES'])==card
    start=time.time()
    print('Start',name,card,time.ctime(),flush=True)
    with (ROOT/(name+'.log')).open('xb')as log:
        proc=subprocess.Popen(cmd,env=env,cwd=B/'rpent',stdin=subprocess.DEVNULL,
                              stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            code=proc.wait(timeout=max(1,min(900,finish-time.monotonic())))
        except (subprocess.TimeoutExpired,KeyboardInterrupt):
            # Only this isolated child and its service group. The queue owns a separate session.
            os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
            code=-1
    end=time.time()
    print('End',name,card,code,round(end-start,2),flush=True)
    return dict(start=start,end=end,code=code)


def schedule():
    return [
        {5:'timing-fresh84',6:'timing-swap84'},
        {5:'native-recenter-84',6:'central-recenter-84'},
        {5:'central-regrasp-84',6:'native-regrasp-84'},
        {5:'prospective90-5',6:'prospective90-6'},
        {5:'closed86',6:'gbuffer85'},
        {5:'width84',6:'tg84'}]


def usage():
    lines=subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=index,memory.used',
                    '--format=csv,noheader,nounits'],text=True,timeout=12)
    values={int(line.split(',')[0]):int(line.split(',')[1])for line in lines.splitlines()}
    assert sorted(values)==[5,6]
    return values


def check(rounds):
    for jobs in rounds:
        for card,name in jobs.items():
            cmd,env=experiment(card,name)
            assert Path(cmd[0]).exists() and Path(cmd[2]).is_file() and int(env['CUDA_VISIBLE_DEVICES'])==card
            assert not (ROOT/name).exists()and not (ROOT/(name+'.log')).exists()
    assert all((ROOT/'survey79'/str(seed)/'frames.npz').is_file()for seed in [0,281,53,234])
    print('plan',rounds,usage(),flush=True)


def go(dest,rounds,budget):
    check(rounds)
    assert not dest.exists()
    finish=time.monotonic()+budget
    results={}
    with ThreadPoolExecutor(max_workers=2)as pool:
        for batch in rounds:
            if time.monotonic()>finish-60:break
            mem=usage()
            todo={name:pool.submit(execute,card,name,finish)for card,name in batch.items() if mem[card]<1024}
            peaks={k:mem[k]for k in batch}
            samples=[]
            while any(not f.done()for f in todo.values()):
                try:
                    mem=usage()
                    samples.append([round(time.time(),1),mem[5],mem[6]])
                    for k in peaks:peaks[k]=max(peaks[k],mem[k])
                except (OSError,subprocess.SubprocessError):pass
                time.sleep(1)
            for card,name in batch.items():
                if name not in todo:
                    results[name]=dict(card=card,skipped=mem[card])
                    continue
                try:row=todo[name].result()
                except Exception:
                    traceback.print_exc()
                    row=dict(code=-2)
                results[name]=dict(card=card,**row,peak_mib=peaks[card])
            q.save(ROOT/(next(iter(batch.values()))+'-memory.json'),samples)
            q.save(dest,results)
            if ('prospective90-5' in batch.values() and
                all(results[name].get('code')==0 for name in batch.values())):
                # These are *new* predictions. Commit the forecast before the separate full evaluation.
                cmd=[q.PY,'-Bu',OPS/'sim_screen90.py','join',ROOT/'prospective90-5',ROOT/'prospective90-6']
                rc=subprocess.run(cmd,cwd=B/'rpent',env={**os.environ,'CUDA_VISIBLE_DEVICES':''}).returncode
                print('Prospective report',rc,flush=True)
    return results


if __name__=='__main__':
    if sys.argv[1]=='check':check(schedule())
    elif sys.argv[1]=='run':
        go(ROOT/'window84.json',schedule(),1500)
    else:raise ValueError('expected check or run')
