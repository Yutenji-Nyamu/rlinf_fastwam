"""Witness that duplicate prefix keys keep their own labels and future actions."""
from compact182 import *
def representatives(root,ds,data,count):
    """Use representatives actually selected for each part, not a global look-up across parts."""
    sched=json.loads((root/'draws32.json').read_bytes())
    draws=np.load(root/'draws32.npy',mmap_mode='r')
    assert len(draws)==sched['steps']*32
    tasks=np.array([r['t'] for r in data.rows])
    rand=np.random.default_rng(75182)
    pairs=defaultdict(list); total=0; saved=0
    for part,(lo,hi) in enumerate(zip(sched['edges'],sched['edges'][1:])):
        path=root/'active'/f'32-{part}'
        keys=np.load(path/'slots.npy',mmap_mode='r')
        order=np.load(path/'order.npy',mmap_mode='r')
        active=np.unique(draws[lo*32:hi*32])
        assert np.array_equal(active,np.flatnonzero(keys>=0))
        assert np.array_equal(keys[order],np.arange(len(order)))
        rep=order[keys[active]]
        different=active!=rep
        retain=active[different];reps=rep[different]
        assert len(retain)+len(order)==len(active)
        assert (retain>=ds.NEW).all() and (reps>=ds.NEW).all()
        which=tasks[data.map[retain-ds.NEW,0]]
        assert np.array_equal(which,tasks[data.map[reps-ds.NEW,0]])
        for task in np.unique(which):
            i=np.flatnonzero(which==task)
            pairs[int(task)].extend((int(retain[x]),int(reps[x])) for x in rand.choice(i,min(len(i),count),replace=False))
        total+=len(active)
        saved+=len(retain)
    assert total-saved==sched['cache_slots']
    result=[]
    for task,options in sorted(pairs.items()):
        result.extend((task,*options[i]) for i in rand.choice(len(options),min(count,len(options)),replace=False))
    return result,dict(parts=len(sched['maps']),before=total,after=total-saved,shared=saved)

def main():
    import torch
    from build182 import A,deck,read,write
    sys.path.insert(0,str(deck(32,12,'smoke')))
    import train142 as tr,style_data152 as ds
    from openpi.training import data_loader as dl
    from rlinf.data.storage.lerobot import resolve_lerobot_repo_id
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
    torch.set_num_threads(1)
    _,cfg=tr.prepare('check')
    ref=read(Path(cfg.actor.mix142))['all'][0]['root'];model=cfg.actor.model
    c=get_openpi_config(model.openpi.config_name,model_path=model.model_path,repo_id=resolve_lerobot_repo_id(ref),data_kwargs=model.openpi_data)
    dc=c.data.create(c.assets_dirs,c.model)
    which=sys.argv[1] if len(sys.argv)>1 else 'original'
    assert which in ('original','joint','test-parts')
    root=A.parents[1]/'handoff182/joint' if which=='joint' else A/'row_audit'
    info=read(root/'dense158/manifest159.json')
    data=ds.Sources(info,ds.table(info),None)
    z=dl.transform_dataset(data,dc)
    if which=='original':
        key=np.load(root/'aliases.npy')
        chosen=np.flatnonzero(key!=np.arange(len(key)))
        trials=[(0,int(t),int(key[t]))for t in np.random.default_rng(75182).choice(chosen,size=min(128,len(chosen)),replace=False)]
        report=dict(total_aliases=len(chosen))
    else:trials,report=representatives(root,ds,data,64)
    results=defaultdict(lambda:dict(tested=0,different=0))
    different=0
    for task,t,j in trials:
        u=t-ds.BASE;v=j-ds.BASE
        a=data[u];b=data[v]
        assert a['prompt']==b['prompt'] and all(torch.equal(a[k],b[k]) for k in a if k not in ('prompt','action'))
        x,y=z[u],z[v]
        def compare(a,b):
            if isinstance(a,dict):
                assert set(a)==set(b)
                for k in a:compare(a[k],b[k])
            else:assert np.array_equal(a,b)
        for name in x:
            if name!='actions':compare(x[name],y[name])
        changed=int(not np.array_equal(x['actions'],y['actions']))
        different+=changed
        results[task]['tested']+=1
        results[task]['different']+=changed
    row=dict(**report,tested=len(trials),different_action=different,fields=list(x),tasks=dict(results))
    if which=='original':
        assert len(trials)==128 and different>0
        write(root/'probe.json',row)
    else:
        assert len(trials)>0 and different>0
        write(A/f'prefix-{which}-witness.json',row)
    print(row,flush=True)
if __name__=='__main__':main()
