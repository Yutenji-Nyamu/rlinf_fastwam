"""Read-only preview of new style and follow data. Supply one manifest per new version."""
from pathlib import Path
import os,sys,hashlib,shutil,json,subprocess
import numpy as np
from switch155 import M,G,read,write
from capture155 import DST as P,items
from mix_follow154 import extend,make,BANK
OLD=M/'frames152'
STAGE=G/'preview155'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def package():
    # Keep the eight recoveries byte-identical, retime only 102 style demonstrations.
    old=read(OLD/'manifest.json')
    recipe={r['key']:r for r in items()}
    out=[];first={};errs=[];stale=0
    for src in old:
        key=src['key']
        if src['style']=='recovery':
            assert sha(OLD/(key+'.npz'))==src['sha']
            out.append(src)
            continue
        f=P/(key+'.npz')
        plan=recipe[key]
        assert sha(M/plan['path'])==plan['sha256']
        with np.load(f)as z:
            r=json.loads(str(z['meta']));n=r['n']
            assert all(r[i]==plan[i] for i in ('key','seed','episode','style','sha256','n','tag'))
            assert r['episode']==src['episode'] and r['max_err']<1e-5
            rgb=z['rgb'];q=z['q'];state=z['physical']
        assert rgb.shape==(40,3,240,320,3) and rgb.dtype==np.uint8 and q.shape==(n+1,14)
        assert state.shape==(n,12) and np.isfinite(q).all() and np.isfinite(state).all()
        assert r['starts']==np.rint(np.linspace(0,n-1,40)).astype(int).tolist()
        assert np.array_equal(first.setdefault(r['seed'],rgb[0].copy()),rgb[0])
        with np.load(M/r['path'])as tr:
            assert r['events']==json.loads(str(tr['events']))
            assert np.allclose(state[:,:6],tr['xyz'][:n,:6],atol=1e-5,rtol=0)
            assert np.allclose(state[:,6:],tr['tcp'][:n],atol=1e-5,rtol=0)
        errs.append(r['max_err'])
        for k,v in [('rgb',rgb),('q',q)]:
            file=P/(key+'-'+k+'.npy')
            if not file.exists():
                with file.with_suffix('.tmp').open('wb')as t:np.save(t,v)
                file.with_suffix('.tmp').replace(file)
            assert np.array_equal(np.load(file,mmap_mode='r'),v)
        r.update(text=src['text'],stop=n,sha=sha(f))
        out.append(r)
    assert len(first)==34 and len(out)==110 and len(errs)==102
    doc=read(BANK/'manifest.json')
    added=extend(M,out)
    assert len(added)-len(out)==186
    keys={x['key']:x for x in out}
    # Test the former cache shortcut before deciding whether it is safe to reuse it.
    oldkeys={x['key']:x for x in old}
    for j,spec in enumerate(doc['pairs']):
        f=BANK/(spec['name']+'.npz')
        assert sha(f)==spec['sha256']
        for i in [0,1]:added[len(out)+j*2+i]['sha']=spec['sha256']
        key=spec['key'];time=spec['start'];src=keys[key]
        with np.load(f)as data:
            oldpos=oldkeys[key]['starts'].index(time)
            d=OLD if src['style']=='recovery'else P
            if not (src['starts'][oldpos]==time and spec['text']==src['text']
                and np.array_equal(data['rgb'],np.load(d/(key+'-rgb.npy'),mmap_mode='r')[oldpos])
                and np.array_equal(data['state'],np.load(d/(key+'-q.npy'),mmap_mode='r')[time])):
                stale+=1
    write(P/'manifest.json',added)
    out=dict(manifest=sha(P/'manifest.json'),seeds=len(first),styles=len(errs),camera_images=len(errs)*120,
             max_error=max(errs),prior_index_unsafe=stale,style_starts=4080,base=20080,
             recovery=sum(len(r['starts'])for r in out if r['style']=='recovery'),follow=186)
    assert out['recovery']==624
    write(P/'packed.json',out)
    print('PACK',out,flush=True)

def setup():
    root=G/'train152'
    STAGE.mkdir(exist_ok=True)
    for src in root.iterdir():
        if src.suffix not in ('.py','.json'):continue
        if src.name=='style_data152.py':
            code=make(src.read_text())
            old="return __import__('mix_follow154').extend(Path(cfg.actor.retry_root148),json.loads(x))"
            assert code.count(old)==1 and code.count('frames152')==3
            code=code.replace(old,"return json.loads(x)").replace("frames152","frames155")
            # Recovery files are immutable. Leave them in their original storage.
            a="np.load(self.h/(r['key']+'-'+x+'.npy'),mmap_mode='r')"
            assert code.count(a)==1
            code=code.replace(a,"np.load((self.h.parent/'frames152' if r['style']=='recovery' else self.h)/(r['key']+'-'+x+'.npy'),mmap_mode='r')")
        elif src.name=='train142.py':
            code=src.read_text().replace("def main(mode):","def main(mode):\n    raise RuntimeError('Dataset preview only')")
            assert 'Dataset preview only' in code
            code=code.replace("a.gar_parent=str(jobs/'gar143-one/checkpoints/global_step_48000')","a.gar_parent=str(raw)")
        else:
            shutil.copy2(src,STAGE/src.name);continue
        compile(code,src.name,'exec')
        write(STAGE/src.name,code)
    shutil.copy2(M/'mix_follow154.py',STAGE/'mix_follow154.py')

def test():
    sys.path.insert(0,str(STAGE))
    import train142 as tr,style_data152 as source,style_cache152 as cache
    import torch
    torch.set_num_threads(1)
    job,cfg=tr.prepare('run')
    assert cfg.actor.gar_parent==read(G/'finished.json')['raw']
    bank=source.metadata(cfg)
    s=source.Sources(P,bank.info,bank.pairs,None)
    assert len(bank.follow)==186 and len(bank.rec)==624
    assert len(bank.priority)==source.NEW+cfg.actor.new152
    assert cfg.actor.new152==4080*2+624+186
    assert len({cache.locate(i) for i in range(source.NEW,len(bank.priority))})==cfg.actor.new152
    details=read(P/'packed.json')
    assert cfg.actor.dataset152==details['manifest']
    styles=0
    for j,(ri,i,drop) in enumerate(bank.pairs):
        r=bank.info[ri]
        key=source.NEW+j
        if r['style']=='follow':continue
        if r['style']=='recovery':
            if i==0:assert s[key-source.BASE]['prompt']==r['text']
            continue
        if drop:continue
        a=s[key-source.BASE];b=s[key+1-source.BASE]
        assert a['prompt']==source.mark(r['text'],r['style']) and b['prompt']==r['text']
        assert all(torch.equal(v,b[k]) for k,v in a.items() if k!='prompt')
        size=int(bank.lengths[key-source.BASE])
        assert 0<size<=50 and not (bank.priority[key][size:]<5).any()
        assert np.isfinite(a['action'].numpy()).all()
        styles+=1
    assert styles==4080
    for i in range(0,len(bank.follow),2):
        j=bank.follow[i]
        a,b=s[j-source.BASE],s[j+1-source.BASE]
        assert a['prompt']==b['prompt'] and not a['prompt'].startswith('Style:')
        assert all(torch.equal(a[k],b[k])for k in a if k not in ('action','prompt'))
        only=bank.priority[j]<=1
        assert only.sum()==6 and np.array_equal(bank.priority[j],bank.priority[j+1])
        assert not torch.equal(a['action'][only],b['action'][only])
    picks=[int(bank.index(i))for i in range(32000)]
    assert max(picks)<len(bank.priority)
    n=sum(i>=bank.follow[0]for i in picks)
    bank.start=16000
    assert [int(bank.index(j)) for j in range(64)]==picks[16000:16064]
    details.update(checked_styles=styles,slots=cfg.actor.new152,unique_starts=24970,
                   paired=93,observed_follow=n,draws=32000,resume_count=64)
    write(M/'ready155.json',details)
    print('CHECKED',details,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='test':
        test()
    elif sys.argv[1]=='pack':
        package()
    else:
        from run152 import PY,env,B
        setup()
        if sys.argv[1]=='check':
            print('preview prepared',STAGE.name)
        elif sys.argv[1]=='start' and not all((P/(r['key']+'.npz')).exists() for r in items()):
            import time
            todo=items()
            while (M/'collect155.py.pid').is_file() and (Path('/proc')/(M/'collect155.py.pid').read_text().strip()).exists():
                if (P/'collected.json').exists():break
                time.sleep(8)
            missing=[r['key'] for r in todo if not (P/(r['key']+'.npz')).is_file()]
            if missing:
                print('Await remaining scenes',missing,flush=True)
            else:
                subprocess.run([sys.executable,'-Bu',__file__,'start'],check=True)
        else:
            env0=dict(env(STAGE),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            for action in ('pack','test'):
                subprocess.run([PY,'-Bu',__file__,action],env=env0,cwd=B,check=True)
