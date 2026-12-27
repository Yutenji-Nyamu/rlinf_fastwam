"""Freeze the 100k midpoint. Read existing scores, never call the policy or simulator."""
import csv,io,json,hashlib,os,re,sys,subprocess,zipfile,tempfile,fcntl
from pathlib import Path
import numpy as np
U=Path(__file__).resolve().parent
R=U.parent
A=R/'five182'
H=R.parent/'handoff182'
M=H/'mid182'
D=R/'multi181'
S=Path('/data2')/Path.home().name/'gar182-mid-eval'
S.mkdir(exist_ok=True)
assert S.resolve()==S and S.stat().st_uid==os.getuid()
lock=(U/'pack.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def read(f):return json.loads(f.read_bytes())
sha=read(M/'pinned.json')['sha256']
assert read(M/'returned.json')['rc']==0 and read(M/'result.json')['sha256']==sha
assert sha=='f083c088545ea5e4d5a345b49a983e15b9c70c68a46cf6007540c885d7714065'
def encode(x):
    s=(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n').encode()
    assert os.fsencode(Path.home().name) not in s
    assert not re.search(rb'(?i)/(data2?|home)/|bearer |ssh-rsa|password|api_key|access_token|token=|127\.0\.0\.1',s)
    return s
def put(z,k,b,compress=False):
    assert re.fullmatch('[A-Za-z0-9_./-]+',k)and not k.startswith('/') and '..'not in k
    e=zipfile.ZipInfo(k,(2026,12,27,0,0,0))
    e.compress_type=zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    z.writestr(e,b)
def digest(f):
    h=hashlib.sha256()
    with f.open('rb')as src:
        for b in iter(lambda:src.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def arr(z,k,f):
    assert not f.is_symlink() and f.is_file()
    with zipfile.ZipFile(f)as src:
        for item in src.namelist():
            assert re.fullmatch(r'[a-zA-Z0-9_.-]+\.npy',item)
            with src.open(item)as raw:
                assert re.search(b"'descr': '[|<>][fiub][0-9]+'",raw.read(128)),item
    put(z,k,f.read_bytes())
def video(images,dest):
    assert images.shape[1:]==(3,240,320,3)and images.dtype==np.uint8
    grid=np.concatenate([images[:,i]for i in range(3)],axis=2)
    subprocess.run(['ffmpeg','-nostdin','-y','-loglevel','error','-threads','1','-filter_threads','1','-f','rawvideo','-pix_fmt','rgb24','-s','960x240','-framerate','2','-i','-','-an','-c:v','libx264','-threads','1','-pix_fmt','yuv420p','-crf','17','-preset','veryfast','-movflags','faststart',str(dest)],input=grid.tobytes(),check=True)
    v=dest.read_bytes()
    assert v[4:8]==b'ftyp'
    return v
def seal(f,rec):
    dst=S/f.name[:-5]
    with zipfile.ZipFile(f)as z:
        assert len(set(z.namelist()))==len(z.namelist()) and z.testzip() is None
    if dst.exists():assert digest(dst)==digest(f)
    f.replace(dst)
    files[dst.name]=dict(sha256=digest(dst),bytes=dst.stat().st_size,**rec)
    print('validated',dst.name,rec,flush=True)
files={};rows=[]
panel=read(A/'halfseeds182.json')
assert len(panel)==5
scores=read(U/'runcheck182.json')['panel']['tasks']
for t,b in enumerate(panel):
    name=b['task'];bank=read(D/'tasks'/name/'bank.json')
    assert b['sha256']==bank['sha256']and len(set(b['seeds']))==48
    file=S/(name+'.zip.part')
    with zipfile.ZipFile(file,'w')as z,tempfile.TemporaryDirectory(dir=S)as tmp:
        put(z,'panel.json',encode(b),True)
        put(z,'scenes.json',encode({str(s):bank['by_seed'][str(s)]for s in b['seeds']}),True)
        for mode in ['native','autonomous','reactive']:
            for seed,mark in zip(b['seeds'],b['marks']):
                native=mode=='native'
                if native:d=(D/'tasks' if t==0 else M/'native')/name/'episodes'/f'seed-{seed}'
                else:d=M/('scores'if mode=='reactive'else mode)/'100000'/str(t)/'5'/str(seed)
                assert d.resolve()==d or (native and t==0 and d.resolve().is_relative_to(D) and d.resolve().name==f'seed-{seed}')
                o=read(d/'result.json')
                assert o['task']==name and o['seed']==seed and o['steps']>0
                assert o.get('language',o.get('text'))==bank['by_seed'][str(seed)]['text']
                pre=f'{mode}/{seed}/'
                if native:
                    arr(z,pre+'rollout.npz',d/'rollout.npz');arr(z,pre+'rgb.npz',d/'rgb.npz')
                    with np.load(d/'rollout.npz')as q:assert len(q['issued14'])==o['steps']
                    with np.load(d/'rgb.npz')as q:im=q['rgb']
                else:
                    assert o['checkpoint']==sha and not o['errors'] and o['scenes']==b['sha256']
                    arr(z,pre+'tape.npz',d/'tape.npz')
                    with np.load(d/'tape.npz')as q:
                        im=q['images']
                        assert len(q['commands'])==o['steps'] and len(q['states'])==o['steps']+1
                    rx=b''.join(encode(json.loads(y))for y in (d/'reaction.jsonl').read_bytes().splitlines())
                    if mode=='autonomous':assert not rx
                    put(z,pre+'reaction.jsonl',rx,True)
                put(z,pre+'result.json',encode(o),True)
                put(z,pre+'review.mp4',video(im,Path(tmp)/'review.mp4'))
                rows.append(dict(task=name,seed=seed,origin=mark,mode=mode,success=int(o['success']),steps=o['steps'],calls=len(o['calls']),rgb_times=len(im),volume=name+'.zip',folder=pre))
            assert sum(r['success']for r in rows if r['task']==name and r['mode']==mode)==scores[name]['all']['success'][mode]
    seal(file,dict(episodes=144,steps=sum(r['steps']for r in rows if r['task']==name)))
assert len({(r['task'],r['seed'],r['mode'])for r in rows})==len(rows)==720
with (S/'hub182_cases.csv').open('w',newline='')as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
    w.writeheader();w.writerows(rows)
file=S/'follow.zip.part'
with zipfile.ZipFile(file,'w')as z:
    for fn in ['100000.json','cases.json','done.json']:
        put(z,fn,encode(read(M/'follow'/fn)),True)
    arr(z,'100000.npz',M/'follow/100000.npz')
    with np.load(M/'follow/100000.npz')as q:assert len(q.files)==3215
    assert len(read(M/'follow/100000.json')['rows'])==778
seal(file,dict(groups=778,outputs=3215))
file=S/'sampling.zip.part'
with zipfile.ZipFile(file,'w')as z:
    j=H/'joint'
    for f in [j/'catalog.npy',j/'lengths.npy',j/'draws32.npy',*sorted((j/'active').glob('32-*/*.npy'))]:
        v=np.load(f,mmap_mode='r',allow_pickle=False)
        assert not v.dtype.hasobject and v.dtype.kind in 'iufb'
        put(z,f.relative_to(j).as_posix(),f.read_bytes(),True)
    for f in [j/'draws32.json',j/'population.json']:
        put(z,f.name,encode(read(f)),True)
    hist=read(Path('/data')/Path.home().name/'models/protected-eval/gar182-five-mid-20261227/checkpoint-loss-history.json')
    assert len(hist)==200
    put(z,'loss-through-100000.json',encode(hist),True)
seal(file,dict(samples=6400000,used_through_step=100000))
meta=dict(model=sha,experiments=files,rows=len(rows),video='Decision-time RGB review, 2 images/s, three cameras. Not full-frame recording.',steps=sum(r['steps']for r in rows),rgb_times=sum(r['rgb_times']for r in rows))
(S/'benchmark.json').write_bytes(encode(meta))
(U/'packed.json').write_bytes(encode(meta))
print('complete',len(files),len(rows))
