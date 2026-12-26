"""Witness that duplicate prefix keys keep their own labels and future actions."""
from compact182 import *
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
    root=A/'row_audit'
    info=read(root/'dense158/manifest159.json')
    data=ds.Sources(info,ds.table(info),None)
    z=dl.transform_dataset(data,dc)
    key=np.load(root/'aliases.npy')
    chosen=np.flatnonzero(key!=np.arange(len(key)))
    trials=np.random.default_rng(75182).choice(chosen,size=min(128,len(chosen)),replace=False)
    different=0
    for t in trials:
        j=int(key[t])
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
        different+=int(not np.array_equal(x['actions'],y['actions']))
    row=dict(total_aliases=len(chosen),tested=len(trials),different_action=different,fields=list(x))
    assert len(trials)==128 and different>0
    write(root/'probe.json',row);print(row,flush=True)
if __name__=='__main__':main()
