"""Isolated opt-in retry sampler. Keep legacy source, cache identities and runs untouched."""
from pathlib import Path
import shutil,os,sys
def stage(base):
    src=base/'train143';dst=base/'train148'
    here=Path(__file__).resolve().parent
    assert not dst.is_symlink()
    dst.mkdir(exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.suffix in ('.py','.json'):shutil.copyfile(f,dst/f.name)
    shutil.copyfile(here/'retry_data148.py',dst/'retry_data148.py')
    def change(name,edits):
        p=dst/name
        text=p.read_text()
        for x,y in edits:
            if text.count(x)!=1:raise ValueError((name,x))
            text=text.replace(x,y)
        compile(text,name,'exec')
        p.write_text(text)
    change('train142_cache.py',[('from train142_data import RAW, REC','from train142_data import RAW, REC\nfrom retry_data148 import N\nREC+=N'),
        ('dict(frames=1245,','dict(frames=1245+N,'),('spec3.update(frames=1245,','spec3.update(frames=1245+N,')])
    change('train142_worker.py',[('from train142_data import loader,metadata,RAW','from retry_data148 import loader,metadata\nfrom train142_data import RAW')])
    change('train142_check.py',[('from train142_data import loader,metadata,RAW,REC','from retry_data148 import loader,metadata,N\nfrom train142_data import RAW,REC\nREC+=N')])
    for name in ('train142_worker.py','train142.py','train142_check.py'):
        path=dst/name
        text=path.read_text().replace('gar143-one','gar148-one').replace('probe143','probe148').replace('One143','One148')
        if name=='train142.py':
            text=text.replace('    return root/name,cfg',"    from retry_data148 import configure\n    return root/name,configure(cfg,HERE.parent/'review146')")
        compile(text,name,'exec')
        path.write_text(text)
    return dst

def test(job):
    import json,torch,numpy as np
    from omegaconf import OmegaConf
    from retry_data148 import Retry,configure,metadata,attach,OLD,N
    from train142_cache import groups
    root=Path(__file__).resolve().parent
    cfg=configure(OmegaConf.load(max(job.glob('launches/*/size_ranking.yaml'))),root)
    sample=metadata(cfg);sample.extra=attach(cfg,root)
    ids=np.arange(OLD,OLD+N)
    specs=list(groups(ids.tolist()))
    assert specs[0][2]==list(range(1245,1257))
    seen={}
    for i in range(35000):
        key=sample.index(i)
        if key>=OLD and key not in seen:
            data=sample[i]
            assert int(data['size_visual_frame'])==key and data['size_action_count']==50
            seen[key]=data
        if len(seen)==N:break
    assert len(seen)==N
    actions=np.stack([seen[i]['actions'] for i in ids])
    counts=[]
    for k in range(5):
        v,mask,ok,hints=sample.prepare(actions,ids,0,0,budget=k)
        assert ok.all() and torch.equal(hints[mask],v[...,:14][mask])
        counts.append(int(mask.sum()))
    assert counts==[0,12,84,156,156]
    print('real recovery',actions.shape,counts,flush=True)
    from train142 import prepare
    _,ready=prepare('check')
    assert ready.actor.addition143==cfg.actor.addition143
    import train142_check
    train142_check.run(ready)
    print('bridge ok',flush=True)
if __name__=='__main__':test(Path(sys.argv[1]))
