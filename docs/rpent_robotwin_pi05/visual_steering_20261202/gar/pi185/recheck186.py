"""One isolated A/B/A after the native panel, with equal RNG inputs and unchanged training workers."""
from pathlib import Path
import os, sys, json, shutil, subprocess, time, traceback
HERE = Path(__file__).resolve().parent
P = HERE.parent
H = P.parent
D = H.parent / 'main185-joint-64-12'
A = H.parent / 'review146/five182'
N = H / 'native186'
sys.path[:0] = [str(D),str(A),str(A.parent)]
from paired185 import change, compare, digest, read, save, subdeck


def instrument(trial):
    # Only a probe deck has these edits. Make the per-rank, per-microbatch
    # noise sequence repeatable even if the independent actors start differently.
    for name, entries in {
        'train142_worker.py': [
            ('        obs,actions,lengths,keys=batch', '''
        assert self.job117.name=='probe152' and self.cfg.runner.max_steps==36
        global trace186
        import random
        trace186=(self.job117,self._rank,2*self.step117+len(self.partial185))
        seed=20261229+1000*self._rank+trace186[-1]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)'''),
            ('    y=impose(model.sample_noise(a.shape,device),a,m)', '''
    import hashlib
    folder,rank,micro=trace186
    def fingerprint(x):
        raw=x.detach().contiguous().view(torch.uint8).cpu().numpy()
        return hashlib.sha256(memoryview(raw).cast('B')).hexdigest()
    with (folder/f'trace-{rank}-{micro}.json').open('x') as out186:
        json.dump([fingerprint(z) for z in (a,n,m,y,obs.state)],out186)''')],
        'perf152.py': [('    def pre(*args,**kw):','    snapshots["w0"]=digest(False)\n')]
    }.items():
        file = trial/name
        src = file.read_text()
        for before, extra in entries:
            replacement = (before+extra if name!='perf152.py' else
                           extra+before)
            src = change(src,before,replacement)
        compile(src, name, 'exec')
        file.write_text(src)


def traces(doc):
    job=Path(doc['job'])
    return [read(job/f'trace-{r}-{i}.json') for r in range(2) for i in range(72)]


def gate(records,sha):
    b=records['candidate']
    trace=traces(b)
    checks=[]
    for case in ['baseline','repeat']:
        doc=records[case]
        test=compare(doc,b,sha)
        matches=sum(x==y for x,y in zip(trace,traces(doc)))
        w0=all(c['w0'][0]>0 for c in test['baseline']['checks'])
        checks.append(dict(test, input_matches=matches, initial_present=w0))
    return dict(comparisons=checks,approved=all(x['approved'] and x['initial_present']
                and x['input_matches']==144 for x in checks),sha=sha)


def pilot():
    f=read(A/'foreground.json')
    if f['phase']!='fill' or f['part'] not in range(6,11):return
    if (P/'locked186-start.json').exists() or (D/'adopt185.json').exists():return
    if not (N/'done.json').exists() or (N/f"part-{f['part']}.json").exists():return
    parent=Path('/proc',str(os.getppid()))
    assert f['pid']==int((parent/'status').read_text().split('PPid:')[1].split()[0])
    assert f['name']=='pi185_train' and f['pid']==read(N/'queue.json')['owner']
    assert str(D/'train142.py').encode() in (parent/'cmdline').read_bytes().split(b'\0')
    assert os.environ['CUDA_VISIBLE_DEVICES']=='5,6' and not any(A.glob('hold.*'))
    assert read(D/'active159.json')['part']==f['part'] and read(N/'done.json')['rollouts']==240
    import maps174, switch128
    if maps174.available()<=220:return
    approval=read(P/'locked186-schedule.json')
    assert approval['sha']==digest(Path(__file__)) and approval['ahead']==digest(D/'ahead185.py')
    trial=D.parent/f'locked186-{os.getpid()}'
    begin=time.time()
    with (P/'locked186-start.json').open('x') as out:
        json.dump(dict(part=f['part'],start=begin,trial=str(trial)),out)
    root=H/'joint185'
    subdeck(D,trial,root)
    instrument(trial)
    sha=digest(trial/'ahead185.py')
    assert sha==approval['ahead']
    env=dict(os.environ,PYTHONPATH=os.environ['PYTHONPATH'].replace(str(D),str(trial)))
    records={}
    path=root/'active'/trial.name
    path.mkdir()
    for file in ['slots.npy','order.npy','map.json']:
        shutil.copyfile(root/'active/64-0'/file,path/file)
    with maps174.lease(path,True):
        for case in ['build','baseline','candidate','repeat']:
            switch128.idle()
            assert read(A/'foreground.json')==f and not any(A.glob('hold.*'))
            if case=='candidate':save(trial/'candidate185.json',dict(approved=True,sha=sha))
            if case=='repeat':(trial/'candidate185.json').rename(trial/'archived186.json')
            print('locked186',case,time.ctime(),flush=True)
            subprocess.run([sys.executable,'-Bu',trial/'train142.py','probe'],
                           env=env,check=True,stdin=subprocess.DEVNULL)
            doc=read(trial/'passed143.json')
            assert trial in Path(doc['job']).parents
            records[case]=doc
            (trial/'passed143.json').rename(trial/(case+'.json'))
    result=gate(records,sha)
    result['seconds_wall']=time.time()-begin
    save(P/'locked186-result.json',result)
    if result['approved'] and read(A/'foreground.json')==f and not any(A.glob('hold.*')):
        assert sha==digest(D/'ahead185.py') and not (D/'adopt185.json').exists()
        save(D/'adopt185.json',dict(approved=True,sha=sha))
    print('locked186',result['approved'],flush=True)


if __name__=='__main__':
    try:
        pilot()
    except Exception:
        traceback.print_exc()
        save(P/'locked186-error.json',dict(at=time.time(),error=traceback.format_exc()[-1200:]))
        raise
