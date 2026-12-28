"""Package 30 x 192 real rollouts as each official panel becomes complete. CPU only."""
import csv,io,json,hashlib,os,re,sys,subprocess,zipfile,tempfile,fcntl,time,shutil
from pathlib import Path
import numpy as np
from protect import expected
U=Path(__file__).resolve().parent
R=U.parent
A=R/'five182'
H=R.parent/'handoff182'
Y=H/'joint'
M=Y/'scores'
D=R/'multi181'
S=Path('/data2')/Path.home().name/'gar182-final-eval'
S.mkdir(exist_ok=True)
assert S.resolve()==S and S.stat().st_uid==os.getuid()
lock=(U/'pack.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def read(f):return json.loads(f.read_bytes())
assert read(U/'model-pre182.json')['weight']==expected[177500]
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

def atom(f,b):
    assert f.resolve()==f
    q=f.with_suffix('.part');assert q.resolve()==q;q.write_bytes(b);q.replace(f)
def mark():
    atom(U/'sealed.json',encode(files))
def safe(f):
    assert f.resolve()==f and f.is_file()
    return f
files=read(U/'sealed.json') if (U/'sealed.json').exists()else{}
for nm,v in files.items():
    assert re.fullmatch(r'[a-zA-Z0-9_.-]+\.zip',nm)
    assert digest(safe(S/nm))==v['sha256']
panel=read(A/'banks182.json')
assert len(panel)==5
if 'follow.zip'not in files:
    file=S/'follow.zip.part'
    with zipfile.ZipFile(file,'w')as z:
        for fn in ['cases.json','done.json']:
            put(z,fn,encode(read(Y/'follow'/fn)),True)
        for ck in expected:
            report=read(Y/f'follow/{ck}.json')
            assert len(report['rows'])==778 and report['step']==f'global_step_{ck}'
            put(z,f'{ck}.json',encode(report),True)
            arr(z,f'{ck}.npz',Y/f'follow/{ck}.npz')
            with np.load(Y/f'follow/{ck}.npz')as q:assert len(q.files)==3215
    seal(file,dict(groups=778,outputs=9645))
    mark()
if 'sampling-final.zip'not in files:
    file=S/'sampling-final.zip.part'
    p=R/'midarchive182'
    old=read(p/'published-eval.json')['files']['sampling.zip']
    path=S.parent/'gar182-mid-eval/sampling.zip'
    assert old['anonymous'] and digest(path)==old['sha256']
    hist=read(Y.parents[4].parents[1]/'models/protected-eval/gar182-five-177500-20261228/checkpoint-loss-history.json')
    assert len(hist)==400
    same=[]
    with zipfile.ZipFile(file,'w')as z,zipfile.ZipFile(path)as prior:
        for f in [Y/'catalog.npy',Y/'lengths.npy',Y/'draws32.npy',*sorted((Y/'active').glob('32-*/*.npy'))]:
            k=f.relative_to(Y).as_posix()
            v=np.load(f,mmap_mode='r',allow_pickle=False)
            assert not v.dtype.hasobject and v.dtype.kind in 'iufb'
            if k in prior.namelist() and prior.read(k)==f.read_bytes():same.append(k)
            else:put(z,k,f.read_bytes(),True)
        for f in [Y/'draws32.json',Y/'population.json']:
            if f.name in prior.namelist() and json.loads(prior.read(f.name))==read(f):same.append(f.name)
            else:put(z,f.name,encode(read(f)),True)
        put(z,'reuse.json',encode(dict(path='evaluation/gar182-100k/sampling.zip',sha256=old['sha256'],reuse=same)),True)
        put(z,'loss-through-200000.json',encode(hist),True)
        pool=read(p/'hub182_pool.json')
        assert pool['starts']==599683 and pool['episodes']==2713
        put(z,'hub182_pool.json',encode(pool),True)
    seal(file,dict(samples=6400000,through=200000,reused=len(same)))
    mark()
for t,b in enumerate(panel):
    name=b['task'];bank=read(D/'tasks'/name/'bank.json')
    assert name in ['put_object_cabinet','handover_block','place_can_basket','place_cans_plasticbox','scan_object']
    assert b['sha256']==bank['sha256']and len(set(bank['seeds']))==192
    deadline=time.monotonic()+24*3600
    while True:
        results=read(M/'results.json')
        summaries={r['ckpt']:r['conditions']for r in results if r['task']==t}
        if set(summaries)==set(expected) and sum(len(x)for x in summaries.values())==6:break
        assert time.monotonic()<deadline
        time.sleep(120)
    for ck,sha in expected.items():
        for channel,style in enumerate(['normal','fast','careful','lift_high'] if ck==177500 else ['normal'],5):
            key=f'{name}-{ck}-{style}.zip'
            if key in files:continue
            assert shutil.disk_usage(S).free>40*2**30
            score=next(r for r in summaries[ck]if r['style']==style)
            assert score['task']==name and score['n']==192
            file=S/(key+'.part');rows=[]
            with zipfile.ZipFile(file,'w')as z,tempfile.TemporaryDirectory(dir=S)as tmp:
                put(z,'panel.json',encode(b),True)
                put(z,'scenes.json',encode(bank['by_seed']),True)
                put(z,'condition.json',encode(score),True)
                for seed in bank['seeds']:
                    d=M/str(ck)/str(t)/str(channel)/str(seed)
                    assert d.resolve()==d
                    o=read(safe(d/'result.json'))
                    assert o['task']==name and o['seed']==seed and o['steps']>0 and o['channel']==channel
                    assert o['text']==bank['by_seed'][str(seed)]['text']
                    assert o['checkpoint']==sha and not o['errors'] and o['scenes']==b['sha256']
                    pre=f'{seed}/'
                    arr(z,pre+'tape.npz',d/'tape.npz')
                    with np.load(d/'tape.npz')as q:
                        im=q['images']
                        assert len(q['commands'])==o['steps'] and len(q['states'])==o['steps']+1
                    rx=b''.join(encode(json.loads(y))for y in safe(d/'reaction.jsonl').read_bytes().splitlines())
                    put(z,pre+'reaction.jsonl',rx,True)
                    put(z,pre+'result.json',encode(o),True)
                    put(z,pre+'review.mp4',video(im,Path(tmp)/'review.mp4'))
                    rows.append(dict(task=name,seed=seed,ckpt=ck,style=style,success=int(o['success']),steps=o['steps'],calls=len(o['calls']),rgb_times=len(im),volume=key,folder=pre))
                assert sum(r['success']for r in rows)==score['success']
                put(z,'index.json',encode(rows),True)
            seal(file,dict(episodes=192,steps=sum(r['steps']for r in rows),success=score['success'],ckpt=ck,style=style,task=name))
            mark()
rows=[]
for nm,v in sorted(files.items()):
    if 'episodes'in v:
        with zipfile.ZipFile(S/nm)as z:rows+=json.loads(z.read('index.json'))
assert len(files)==32 and len({(r['task'],r['seed'],r['ckpt'],r['style'])for r in rows})==len(rows)==5760
csvbuf=io.StringIO()
w=csv.DictWriter(csvbuf,fieldnames=rows[0].keys(),lineterminator='\n')
w.writeheader();w.writerows(rows)
atom(S/'cases.csv',csvbuf.getvalue().encode())
meta=dict(models=expected,experiments=files,rows=len(rows),video='Decision-time RGB review at 2 images/s, three cameras.',steps=sum(r['steps']for r in rows),rgb_times=sum(r['rgb_times']for r in rows))
atom(S/'benchmark.json',encode(meta))
atom(U/'packed.json',encode(meta))
print('complete',len(files),len(rows))
