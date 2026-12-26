"""Build the next complete pool only after the order collection is valid. CPU only."""
from pathlib import Path
import os,sys,time,hashlib,json,subprocess
D=Path(__file__).resolve().parent
M=D.parent
F=M/'round181order'
P=F/'pool604'
T=M.parent/'train174-32-12'
sys.path.insert(0,str(M))
sys.path.insert(0,str(F))
from pool181 import emit,get,link

def prepare(check):
    P.mkdir(exist_ok=True)
    old=F/'pool526'
    for name in ('bank148','bank148.json','speed152.json'):
        if (old/name).exists():link(P/name,old/name)
    path=P/'dense158'
    path.mkdir(exist_ok=True)
    base=get(old/'dense158/manifest159.json')
    plan=get(F/'plan181.json')['order']
    if check:
        audit=get(F/'frames/order181_audit.json')
        assert audit['valid'] and audit['compared']==audit['same_first_image']==34
        new=get(F/'frames/manifest181.json')
        assert len(new)==len(plan)
        for r,z in zip(new,plan):
            assert all(r[k]==z[k]for k in z)
            assert r['stable'] and r['success'] and r['starts']==list(range(r['n']))
            link(path/r['key'],F/'frames'/r['key'])
    else:
        # CPU sizing only. Never expose this file as a training manifest.
        new=[dict(r,starts=list(range(r['n'])),stop=r['n'],cut=0,guide=[0]*r['n'])for r in plan]
    rows=base+new
    assert len({r['key']for r in rows})==len(rows)==496
    assert sum(len(r['starts'])for r in new)==20323
    for r in base:link(path/r['key'],old/'dense158'/r['key'])
    src=(T/'style_data152.py').read_text()
    expr='assert len(self.route)==93 and len(self.follow)>60000'
    assert src.count(expr)==1
    src=src.replace(expr,"assert len(self.route)==len({r['group'] for r in info if r['style']=='follow'}) and self.follow")
    compile(src,'style_data152.py','exec')
    (P/'style_data152.py').write_text(src)
    link(P/'guide174.py',F/'guide174.py')
    emit(path/('manifest159.json' if check else 'sizing.json'),rows)

def test(check):
    import train142
    from omegaconf import OmegaConf,open_dict
    import numpy as np,torch
    sys.path.insert(0,str(P))
    import style_data152 as ds
    from run152 import JOBS
    assert Path(ds.__file__).parent==P
    torch.set_num_threads(1)
    cfg=OmegaConf.load(sorted((JOBS/'gar174-one/launches').glob('*/size_ranking.yaml'))[0])
    cfg=ds.configure(cfg,P if check else F/'pool526')
    if check:
        rows=ds.read(cfg)
        reader=ds.metadata(cfg)
    else:
        rows=get(P/'dense158/sizing.json')
        orig=ds.read
        ds.read=lambda _:rows
        try:reader=ds.metadata(cfg)
        finally:ds.read=orig
    assert len(reader.route)==127
    ids=[reader.index(int(i)*32+j)for i in np.linspace(0,99999,3000,dtype=int)for j in range(32)]
    table=ds.table(rows);assert len(table)+ds.NEW==180976
    hits=[i for i in ids if i>=160653]
    assert len({table[x-ds.NEW][0] for x in hits})==78
    checked=0
    if check:
        src=ds.Sources(P/'dense158',rows,table,None)
        for j in range(len(table)-20323,len(table)):
            row,t,_=table[j]
            data=src[ds.RAW+j]
            q=src.arr[row][1]
            assert np.array_equal(data['observation.state'].numpy(),q[t])
            assert np.array_equal(data['action'].numpy(),q[np.minimum(np.arange(1,101)+t,len(q)-1)])
            assert data['prompt']==rows[row]['text']
            for name in ['cam_high','cam_left_wrist','cam_right_wrist']:
                assert data['observation.images.'+name].shape==(3,240,320)
            checked+=1
    report=dict(status='reader_verified' if check else 'index_simulation',episodes=604,starts=140578,groups=127,
                checked_order_starts=checked,draws=96000,order_draws=len(hits),order_trajectories=78,reader='pool604/style_data152.py',
                anchor_catalog='pool604/guide174.py',horizon=100)
    if check:
        report.update(default='pool604',manifest_sha=cfg.actor.dataset152)
        emit(F/'next.json',report)
    emit(P/('verified.json' if check else 'sizing_report.json'),report)
    print(report,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='test':test(sys.argv[2]=='actual')
    else:
        from run152 import PY,env,B
        os.nice(8)
        check=sys.argv[1]=='wait'
        if check:
            while not (F/'frames/order181_audit.json').exists():time.sleep(30)
            assert get(F/'frames/order181_audit.json')['valid']
            for _ in range(30):
                if (F/'frames/manifest181.json').exists():break
                time.sleep(2)
        prepare(check)
        cfg=dict(env(T),CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none',VK_DRIVER_FILES='/dev/null',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        subprocess.run([PY,'-Bu',__file__,'test','actual' if check else 'plan'],env=cfg,cwd=B,check=True)
