"""Append qualified 100k recoveries in isolation using the measured 188 loaders and cameras."""
import sys,os,subprocess,hashlib,json,shutil
from pathlib import Path
W=Path(__file__).resolve().parent
H=W.parents[1]/'handoff182'
D=H/'recover192'
read=lambda f:json.loads(f.read_bytes())
def save(f,data):
    temp=f.with_suffix('.part')
    temp.write_text(json.dumps(data,ensure_ascii=False))
    temp.replace(f)
def configure(probe=False):
    directory='recover192test' if probe else 'recover192'
    pool='pool188test192' if probe else 'pool188plus'
    work=W.parent/('camtest192' if probe else 'cam192')
    dest=H/directory
    assert W.name=='work188' and not any(x.is_symlink() for x in (dest,H/pool,work))
    assert not (work/'enable-contacts').exists()
    work.mkdir(exist_ok=True);dest.mkdir(exist_ok=True)
    if probe:
        sample=read(D/'keys.json')['keys'][:2]
        assert len(sample)==2
        (dest/'candidate').mkdir(exist_ok=True)
        rows=[]
        for t,s in sample:
            key=f'pi192-{t}-{s}'
            for suffix in ('.json','.npz'):
                shutil.copyfile(D/'candidate'/(key+suffix),dest/'candidate'/(key+suffix))
            rows.append(read(dest/'candidate'/(key+'.json')))
        save(dest/'frozen.json',dict(items=rows,episodes=len(rows),starts=sum(len(x['starts']) for x in rows),
                                     frames=sum(x['n']for x in rows),missing=[]))
    doc=read(dest/'frozen.json')
    n=doc['episodes'];new=doc['starts']
    assert n==len(doc['items'])>0 and new==sum(x['n']-x['cut']for x in doc['items'])
    assert all(x['stable'] and x['success'] and x['original_error']<1e-5 for x in doc['items'])
    assert len({x['control']for x in doc['items']})==n and not doc['missing']
    parent=H/'pool188/full'
    assert read(parent/'check188.json')['episodes']==3011
    assert read(parent/'joint185/population.json')['expanded']==863340
    assert read(parent/'check188.json')['starts']==656531
    sources={}
    for name in ['cohort187','capture187','gpu187','prepare187','teacher187','merge187','pack187',
                 'reader187','finish187','readpi188','idle188']:
        file=W/(name+'.py')
        src=file.read_text()
        sources[name]=hashlib.sha256(file.read_bytes()).hexdigest()
        for a,b in [
            ('pool188',pool),('pool187/full','pool188/full'),
            ("D=H/'recover188'",f"D=H/'{directory}'"),("f'pi188-", "f'pi192-"),
            ('651034,857843,2981','656531,863340,3011'),('2981,857843,651034','3011,863340,656531'),
            ('==30 and sum(',f'=={n} and sum('),('==30 and all(',f'=={n} and all('),
            ('==30 and len(w.',f'=={n} and len(w.'),('E+30)',f'E+{n})'),('added_episodes=30,',f'added_episodes={n},'),
            ("==3011 and meta['starts']==651034+",f"=={3011+n} and meta['starts']==656531+"),
            ('==857843+5497 and len(rows)+108==3011',f'==863340+{new} and len(rows)+108=={3011+n}'),
            ('np.arange(857843,','np.arange(863340,'),('range(2981,3011)',f'range(3011,{3011+n})'),
            ('==656531 and cells.',f'=={656531+new} and cells.'),('new_episodes=30,starts=656531,',f'new_episodes={n},starts={656531+new},'),
            ('check188.json','check192.json'),('pi-read188.json','pi-read192.json')]:
            src=src.replace(a,b)
        if name=='gpu187':
            # There is no following experiment in this pass.
            src=src[:src.index('        # The only allowed extension')]+"        return 0\nif __name__=='__main__':sys.exit(run())\n"
        compile(src,file.name,'exec')
        (work/file.name).write_text(src)
    save(dest/'generation.json',dict(parent='pool188',pool=pool,episodes=n,starts=new,source=sources))
    return work,dest
def run(work,script,*args):
    command=[sys.executable,'-Bu',str(work/(script+'.py')),*args]
    print(script,args,flush=True)
    subprocess.run(command,cwd=work,check=True)
if __name__=='__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    mode=sys.argv[1]
    if mode in ('probe','setup'):
        work,d=configure(mode=='probe')
        run(work,'prepare187','pending')
        run(work,'merge187','dry')
        run(work,'reader187','dry')
        save(d/'verified-dry.json',read(d/'generation.json'))
    elif mode=='pack':
        work=W.parent/'cam192'
        assert read(D/'gpu.done')['episodes']==read(D/'verified-dry.json')['episodes']
        run(work,'prepare187','check')
        run(work,'finish187','run')
        run(work,'reader187','run')
        run(work,'readpi188')
    else:raise ValueError(mode)
