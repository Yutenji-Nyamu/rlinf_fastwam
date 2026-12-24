"""Recover missing full episodes. One process owns one seed only, data and success tests unchanged."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import os,sys,resource,json,subprocess,shutil,time
import numpy as np
from switch155 import M,G,B,read,write
from plan158 import D
from handoff158 import idle
from run152 import JOBS
H=G/'handoff162'
def todo(rows):
    return [r for r in rows if not (D/r['key']/'pass.json').is_file()]
def lanes(rows,n,size):
    groups=defaultdict(list)
    for r in rows:groups[(r['seed'],r['style']=='recovery')].append(r)
    chunks=[group[i:i+size] for group in groups.values() for i in range(0,len(group),size)]
    work=[[] for _ in range(n)]
    loads=[0]*n
    weight=lambda a:sum(r['n']for r in a)
    for group in sorted(chunks,key=weight,reverse=True):
        j=loads.index(min(loads))
        work[j].append(group)
        loads[j]+=weight(group)
    assert sorted(r['key']for w in work for group in w for r in group)==sorted(r['key']for r in rows)
    return work
def inspect(rows,full=False):
    a=Counter();s=Counter();groups=defaultdict(list)
    for r in rows:
        d=D/r['key']
        if not (d/'pass.json').is_file():
            assert not full,r['key']
            continue
        v=read(d/'pass.json')
        assert v['success'] and v['settled'] and (v['control'],v['n'],v['seed'])==(r['control'],r['n'],r['seed'])
        assert np.load(d/'rgb.npy',mmap_mode='r').shape==(r['n'],3,240,320,3)
        assert np.load(d/'q.npy',mmap_mode='r').shape==(r['n']+1,14)
        s[r['style']]+=1
        if r['style']!='recovery':
            a[r['style']]+=1;a['ticks']+=v['n'];a['old_pixel_matches']+=int(v['old_pixels'])
        if r.get('group'):groups[r['group']].append(r)
    for gr in groups.values():
        ref=None
        for r in gr:
            x=np.load(D/r['key']/'rgb.npy',mmap_mode='r')[:r['common']+1]
            if ref is not None:assert np.array_equal(ref,x),r['key']
            else:ref=x
    if full:
        assert len(groups)==93 and a['ticks']==98648 and s['recovery']==20 and sum(s.values())==390
        write(D/'capture.json',dict(time=time.time(),paired=len(groups),rows=a))
    return dict(completed=dict(s),checked=sum(s.values()),matched_groups=sum(len(v)>=2 for v in groups.values()))
def one(i,groups):
    import capture152 as cap
    card=5+i%2
    e=cap.environment(card)
    e.update(SIM_TWIN_TASK='put_object_cabinet',NUMBA_NUM_THREADS='1',RAYON_NUM_THREADS='1')
    e['PYTHONPATH']+=':'+str(B/'ops')+':'+str(G/'eval143')
    assert read(Path(e['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['physical_gpu']==card
    for group in groups:
        if (D/'pause').exists():return
        batch=todo(group)
        if not batch:continue
        assert len({(r['seed'],r['style']=='recovery')for r in batch})==1
        exe=M/('capture159.py' if batch[0]['style']=='recovery' else 'dense158.py')
        key=batch[0]['key']
        assert shutil.disk_usage(D).free>12*2**30
        with (H/(key+'.log')).open('ab')as log:
            start=time.time()
            try:
                rc=subprocess.run([cap.AP,'-Bu',exe,'shoot',json.dumps(batch)],cwd=B/'rpent',env=e,
                        stdout=log,stderr=subprocess.STDOUT,timeout=1200+sum(r['n']for r in batch)*8).returncode
            except subprocess.TimeoutExpired:rc='timeout'
            print(time.ctime(),card,key,len(batch),rc,'pending',len(todo(batch)),round(time.time()-start),flush=True)
def check():
    rows=read(D/'manifest159.json')
    assert len(rows)==len(set(r['key']for r in rows))==390 and sum(r['n']for r in rows)==105852
    pending=todo(rows)
    remain=sum(r['n']for r in pending)
    partial=sum(x.stat().st_blocks*512 for r in pending for x in [D/r['key']/'rgb.part']if x.is_file())
    expected=(remain*691312-partial)/2**30
    batches=lanes(pending,8,4)
    return dict(inspect(rows),pending=len(pending),frames=remain,groups=[len(x)for x in batches],
           extra_gib=round(expected,2),free_gib=round(shutil.disk_usage(D).free/2**30,2))
def collect():
    saved=read(G/'handoff163/saved.json')
    assert read(JOBS/'gar149b-one/retention118.json')['latest']==saved['step']
    assert read(G.parents[1]/'queue.json')['pid']==os.getpid()
    idle()
    lo,hi=resource.getrlimit(resource.RLIMIT_NOFILE)
    if lo<8192:resource.setrlimit(resource.RLIMIT_NOFILE,(min(8192,hi)if hi>0 else 8192,hi))
    rows=read(D/'manifest159.json')
    data=check();print('resume',data,flush=True)
    assert data['free_gib']>data['extra_gib']+27
    for n,size in [(8,4),(6,2),(4,1)]:
        left=todo(rows)
        if not left:break
        assert not (D/'pause').exists()
        work=lanes(left,n,size)
        write(H/'capture-progress.json',dict(remaining=len(left),lanes=n,per_process=size,time=time.time()))
        with ThreadPoolExecutor(n)as pool:list(pool.map(one,range(n),work))
        idle()
    left=todo(rows)
    write(H/'capture-progress.json',dict(remaining=len(left),missing=[r['key'] for r in left],time=time.time()))
    if left:raise RuntimeError('Unverified episodes remain. See capture-progress.json')
    write(H/'verified.json',inspect(rows,True))
