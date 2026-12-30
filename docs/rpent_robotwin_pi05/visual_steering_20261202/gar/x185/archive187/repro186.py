"""Seal X186 artifacts. CPU read-only on training inputs. Only submitted paths are written."""
from msplus187 import HERE, REPO, H, stamp, digest, data, put, read
from pathlib import Path
import re,sys,hashlib,ast,zipfile,os,io,importlib.metadata as md,fcntl,json
import numpy as np
m=HERE.parent;g=m.parent;l=m/'xlong186';p0=m/'xplus186'
x=H/'poolplus186/full';p=x/'x186';e=p/'eval/step-050000';f=e/'scores'
prot=Path('/data')/Path.home().name/'models/protected-eval/gar-x186-50k-20261230'
root=HERE/'repro186'
revision='d5fcac4287d8b7639108054dfb09bb6bf02a4a6a9323f56265034c53f88400c1'
prefix='evaluation/xgar186-50k/'
def check(b):
    bad=re.search(rb'(?i)(?:/(?:home|data2?|root)/|bearer |passw[o]rd|private.key|api_key|access_token|github_pat_|ssh-rsa|ghp_[A-Za-z0-9]{15,}|-----BEGIN |(?:^|[\s=])(?:https?://)?(?:10|172|192)\.\d+\.\d+\.\d+)',b)
    assert os.fsencode(Path.home().name) not in b and not bad, ('review',bad.start()if bad else -1)
    return b
def scrub(b):
    for a,c in [(str(Path('/data2')/Path.home().name),'<COLD>'),(str(Path('/data')/Path.home().name),'<FAST>'),(str(Path.home()),'<HOME>'),('127.0.0.1','localhost')]:
        b=b.replace(a.encode(),c.encode())
    return check(b)
def emit(z,key,b):
    assert key not in z.namelist() and not key.startswith('/')and '..'not in Path(key).parts
    h=zipfile.ZipInfo(key);h.compress_type=zipfile.ZIP_STORED if key.endswith('.npz')else zipfile.ZIP_DEFLATED
    z.writestr(h,b,compresslevel=1)
def source(z):
    paths=set()
    for d,pattern in [(l,r'.*'),(p0,r'.*'),(m/'x186',r'(?:sem.*|recoverwide.*|xremedy.*|xresume.*|memo186|recipe186|guideplan186|xdata|goals186|feed186|servo186)'),
                      (m/'baseline183',r'(?:arm183|tools183|rtcase|observations177|physical|vision10[78]|review185|xpre|xpolicy|xrun)'),
                      (m/'pi185',r'(?:motion|fk185|labels185|encode185|merge185|admit185|produce185|teacher.*|calibrations|objective185)'),
                      (m/'five182',r'(?:eval182|guide182|half182|world182|pairs182|decision182|branch182|pool182|preview182|score182|rollout182|seeds182)')]:
        paths.update(u for u in d.glob('*.py') if re.fullmatch(pattern,u.stem))
    for name in ('manifest.json','evalsolver.py','branch182.py','verify148.py','calibration119.json','reactive142.py','decision182.py','eval142clock.npz','evalworker.py','preview182.py'):
        paths.add(l/'evalext'/name)
    paths.add(l/'installation.json')
    for name in ('halfseeds182.json','branch-pass.json','banks182.json','study.json','sealed.json'):
        paths.add(m/'five182'/name)
    install=read(l/'installation.json')
    assert all(digest(l/k)==v['after'] for k,v in install.items() if isinstance(v,dict) and 'after' in v)
    assert digest(l/'evalext/eval142clock.npz')=='3b9a483b2fb90b37d6c879fc71b4fbc5f7ec4ad1b1e4c9cc34e02e44a4630f40'
    hashes={}
    for src in sorted(paths):
        key=src.relative_to(g).as_posix()
        try:
            assert src.resolve()==src
            b=src.read_bytes()
            hashes[key]=hashlib.sha256(b).hexdigest()
            if src.suffix!='.npz':
                b=scrub(b)
                if src.suffix=='.py':compile(b,key,'exec')
                else:json.loads(b)
            emit(z,key,b)
        except Exception:print('source check',key);raise
    env={'python':sys.version,'packages':{}}
    for n in ('numpy','torch','torchvision','scipy','safetensors','transformers','tensorboard','zstandard','timm','einops','sapien','mplib','curobo','nvidia-curobo','opencv-python','pytorch-kinematics','pyarrow','Pillow'):
        try:env['packages'][n]=md.version(n)
        except md.PackageNotFoundError:pass
    emit(z,'environment.json',data(env));emit(z,'original-digests.json',data(hashes))
    return dict(assets=len(hashes),extension_matches=sum(1 for v in install.values() if isinstance(v,dict)and 'after'in v),
                initial_manifest_unmatched=[k for k,v in read(prot/'sources-run.json').items() if v not in hashes.values()])
def train(z):
    q=read(prot/'prepared50.json')
    assert (q['steps'],q['episodes'],q['starts'],q['windows'])==(50000,2923,640086,12800000)
    assert digest(p/'draws50.npy')==digest(prot/'draws50.npy')==q['draws']
    assert np.array_equal(np.load(p/'draws50.npy',mmap_mode='r').reshape(-1)[:7680000],np.load(p/'draws.npy',mmap_mode='r').reshape(-1))
    assert digest(p/'actions.npy')==q['actions_sha256'] and digest(p/'proprio.npy')==q['proprio_sha256']
    assert digest(x/'effective.json')==q['effective_sha256']
    files=[prot/k for k in 'config.json curve50.json prepared50.json choice.json kinematics.npz holdout.json train.jsonl latest.json panel.json sources-run.json job.json draws50.npy'.split()]
    files+=[p/k for k in 'actions.npy proprio.npy lookup.npy prompts.json sources.json prepared.json'.split()]+[x/'admitted.json',x/'effective.json']
    for src in files:
        b=src.read_bytes()
        if src.name=='sources.json':b=b.replace(b'/data/chunk-000/',b'/<PARQUET0>/')
        if src.suffix in ('.json','.jsonl'):
            try:b=scrub(b)
            except Exception:print('train check',src.name);raise
        emit(z,src.name,b)
    emit(z,'panel48.json',data(dict(revision=revision,tasks=[read(f/f'core-{i}.json')for i in range(5)])))
    base={v.name:stamp(v) for v in sorted((p/'base').iterdir())if v.is_file()and v.suffix in ('.json','.safetensors','.py','.model','.txt')}
    assert q['base']in [b['sha256'] for b in base.values()]
    emit(z,'base-files.json',data(base))
    return {k:q[k] for k in ('starts','episodes','windows','draws','steps','base','batch','active')}
def follow(z):
    versions={}
    for step in (30000,48500,50000):
        d=e/'follow'if step==50000 else p/'follow-progress'/str(step)
        b=read(d/'done.json')
        assert b['revision']==digest(prot/f'step-{step:06d}.pt')
        with np.load(d/'raw.npz')as rec:assert len(rec.files)==b['outputs']==3215
        assert len(read(d/'report.json')['rows'])==b['groups']==778
        versions[str(step)]=dict(groups=778,outputs=3215,revision=b['revision'])
        for k in ('raw.npz','report.json','done.json'):
            raw=(d/k).read_bytes()
            emit(z,f'{step}/{k}',raw if k.endswith('npz')else scrub(raw))
    return versions
def scores(z,mode,t):
    d=read(f/f'core-{t}.json')
    assert d['revision']==revision and d['step']==50000
    seeds=[r['seed']for r in d['rows']];assert len(set(seeds))==len(seeds)==48
    success=stable=0
    for seed in seeds:
        base=f/mode/str(t)/'5'/str(seed)
        record=read(base/'result.json');record.pop('host',None)
        assert record['checkpoint']==revision and record['seed']==seed and record['channel']==5 and record['task']==d['task']
        assert record['reactive']==(mode=='reactive') and record['complete'] and record['settle']==200
        assert record['success']==next(it[mode]for it in d['rows']if it['seed']==seed)
        raw=(base/'tape.npz').read_bytes()
        with np.load(io.BytesIO(raw),allow_pickle=False) as arr:
            assert set(arr.files)==set(record['hashes']) and len(arr['states'])==record['steps']+1
            for k,v in record['hashes'].items():assert hashlib.sha256(arr[k].tobytes()).hexdigest()==v,(t,seed,k)
        emit(z,f'{seed}/result.json',data(record))
        emit(z,f'{seed}/reaction.jsonl',scrub((base/'reaction.jsonl').read_bytes()))
        emit(z,f'{seed}/tape.npz',raw)
        success+=int(record['success']);stable+=int(record['success']and record['stable'])
    return dict(task=d['task'],n=len(seeds),success=success,retained=stable)
def main():
    assert __debug__
    root.mkdir(exist_ok=True);assert root.resolve()==root
    with (HERE/'build186.lock').open('a')as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stats={};files={}
        work=[('runtime',source),('train50',train),('follow',follow)]
        work.extend((f'{k}-{j}',lambda z,k=k,j=j:scores(z,k,j)) for k in ('autonomous','reactive')for j in range(5))
        for key,func in work:
            dest=root/(key+'.zip');tmp=dest.with_suffix('.part')
            with zipfile.ZipFile(tmp,'w')as z:stats[key]=func(z)
            if dest.exists()and stamp(dest)!=stamp(tmp):
                assert key=='train50' and not (HERE/'repro186_sealed.json').exists() and not (HERE/'early-partial-panel.zip').exists()
                dest.rename(HERE/'early-partial-panel.zip')
            if dest.exists():assert stamp(dest)==stamp(tmp)
            else:tmp.replace(dest)
            files[dest.name]=stamp(dest);print(key,stats[key])
        for mode,count in [('autonomous',(177,175)),('reactive',(184,182))]:
            assert tuple(sum(stats[f'{mode}-{j}'][k]for j in range(5))for k in ['success','retained'])==count
        put(root/'inventory.json',data(dict(revision=revision,stats=stats,files=files,repo=REPO)))
        put(root/'README.md',scrub((HERE/'repro186_readme.md').read_bytes()))
        for key in ('inventory.json','README.md'):files[key]=stamp(root/key)
        put(HERE/'repro186_sealed.json',data(dict(repo=REPO,prefix=prefix,files=files)))
        print('SEALED',digest(HERE/'repro186_sealed.json'))
if __name__=='__main__':main()
