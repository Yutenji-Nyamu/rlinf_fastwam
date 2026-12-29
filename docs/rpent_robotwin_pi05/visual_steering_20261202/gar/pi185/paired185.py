"""One paired probe within the existing owner's next fill. Never step a production optimizer."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
import traceback

def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def read(file):
    return json.loads(file.read_bytes())

def save(file, doc):
    tmp = file.with_suffix('.new')
    tmp.write_text(json.dumps(doc, indent=2))
    tmp.replace(file)

def change(text, a, b):
    assert text.count(a) == 1, a
    return text.replace(a,b)

def subdeck(d, trial, root):
    trial.mkdir()
    for file, sha in read(d/'production.json')['code'].items():
        assert digest(d/file) == sha
        src = (d/file).read_text()
        if file == 'train142.py':
            for a,b in [('max_steps=12','max_steps=36'),("r['step']==12","r['step']==36"),
                        ('==384 and','==1152 and'),("['batches']==24","['batches']==72"),
                        ("len(r['loss'])==12","len(r['loss'])==36")]:
                src = change(src,a,b)
        if file == 'train142_worker.py':
            src = change(src, 'max_steps==12:collect','max_steps==36:collect')
            src = change(src,'self.step117<=12','self.step117<=36')
        if file == 'perf152.py':
            src = change(src, 'in (2,3,12):','in (2,3,36):')
            src = change(src, 'in (2,3):','in (2,3,36):')
        compile(src,file,'exec')
        (trial/file).write_text(src)
    for name in ['mix143.json','pool140d_labels.json','label114.json']:
        shutil.copyfile(d/name,trial/name)
    save(trial/'active159.json',dict(part=0,map=str(root/'active'/trial.name/'slots.npy')))

def summarize(doc, check):
    job = Path(doc['job'])
    rows = doc['rows']
    assert job.name == 'probe152' and len(rows) == 2
    assert all(x['cache']['warm_batches'] == 71 and x['cache']['peer_misses'] == 0
               and not x['cache']['raw']['rank_writes'] for x in rows)
    times = [max(a,b) for a,b in zip(*(x['step_seconds'] for x in rows))]
    clean = times[5:35]
    assert len(clean) == 30
    result = dict(median=statistics.median(clean), mean=statistics.mean(clean),
                  seconds=times, gpu=[r['allocated'] for r in rows],
                  checks=[read(job/f'hash-{i}.json') for i in range(2)])
    for r in result['checks']:
        assert all(r[f'{k}{i}'][0] > 0 for k in 'gw' for i in [2,3,36])
    if check:
        result['cpu'] = [read(job/f'ahead185-{i}.json') for i in range(2)]
        assert all(a['hits']==71 and a['checked']==3 and not a['error'] for a in result['cpu'])
    return result

def compare(a,b,sha):
    x,y = summarize(a,False),summarize(b,True)
    equal = x['checks']==y['checks'] and a['updates']==b['updates'] and all(
        all(r[k]==s[k] for k in ('loss','hist','trainable','aux185','channels152'))
        for r,s in zip(a['rows'],b['rows']))
    gain = 1-y['mean']/x['mean']
    passed = equal and gain>.015 and y['median']<x['median'] and max(y['gpu'])<74
    return dict(baseline=x, candidate=y, equal=equal, gain=gain, sha=sha, approved=passed)

def pilot(d):
    g = d.parent
    h = g/'handoff182'
    p = h/'pi185'
    a = g/'review146/five182'
    root = h/'joint185'
    foreground = read(a/'foreground.json')
    if foreground.get('phase')!='fill' or foreground.get('part')!=3:
        return
    if (p/'ahead-start.json').exists():
        return
    parent=Path('/proc',str(os.getppid()))
    assert foreground['pid']==int((parent/'status').read_text().split('PPid:')[1].split()[0])
    assert foreground['name']=='pi185_train' and str(d/'train142.py').encode() in (parent/'cmdline').read_bytes().split(b'\0')
    assert os.environ['CUDA_VISIBLE_DEVICES']=='5,6' and not any(a.glob('hold.*'))
    assert read(d/'active159.json')['part']==3
    trial = g/f'overlap185-{os.getpid()}'
    begin = time.time()
    with (p/'ahead-start.json').open('x') as f:
        json.dump(dict(pid=os.getpid(), start=begin, work=str(trial)),f)
    sys.path[:0] = [str(a),str(a.parent)]
    import switch128 as s
    import maps174
    subdeck(d,trial,root)
    sha = digest(d/'ahead185.py')
    assert sha==digest(trial/'ahead185.py')
    env = dict(os.environ, PYTHONPATH=os.environ.get('PYTHONPATH','').replace(str(d),str(trial)))
    records={}
    path=root/'active'/trial.name
    path.mkdir()
    for f in ['slots.npy','order.npy','map.json']:
        shutil.copyfile(root/'active/64-0'/f,path/f)
    assert maps174.available()>220
    with maps174.lease(path,True):
        for case in ('build','baseline','candidate'):
            s.idle()
            assert read(a/'foreground.json')==foreground and not any(a.glob('hold.*'))
            if case=='candidate':
                save(trial/'candidate185.json',dict(approved=True,sha=sha))
            print('ahead185',case,time.ctime(),flush=True)
            subprocess.run([sys.executable,'-Bu',trial/'train142.py','probe'],
                           env=env,check=True,stdin=subprocess.DEVNULL)
            rec = read(trial/'passed143.json')
            assert trial in Path(rec['job']).parents
            records[case]=rec
            (trial/'passed143.json').rename(trial/(case+'.json'))
    result = compare(records['baseline'],records['candidate'],sha)
    result['seconds_wall']=time.time()-begin
    save(p/'ahead-result.json',result)
    if result['approved']:
        save(d/'adopt185.json',dict(approved=True,sha=sha))
    print('ahead185',result['equal'],result['gain'],result['approved'],flush=True)

def before_fill(d):
    try:
        pilot(d)
    except Exception:
        traceback.print_exc()
        # The owner still controls both GPUs. Never overlap recovery with another driver.
        sys.path.insert(0,str(d.parent/'review146/five182'))
        import switch128 as s
        s.idle()

if __name__=='__main__':
    before_fill(Path(__file__).resolve().parent)
