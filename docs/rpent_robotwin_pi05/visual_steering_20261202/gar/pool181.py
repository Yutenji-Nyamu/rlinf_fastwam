"""Next-run default GAR bank. 108 base, 390 full episodes and both new repair bundles.
This command only builds a manifest and loader view. It never edits the old run.
Place in review146/round181order beside deployed GAR sources.
"""
from pathlib import Path
import sys,os,json,hashlib,subprocess
from collections import Counter
D=Path(__file__).resolve().parent
M=D.parent
G=M.parent
T=G/'train174-32-12'
P=D/'pool526'
DATA=P/'dense158'
get=lambda f:json.loads(f.read_bytes())
def emit(f,o):
    t=f.with_suffix('.tmp')
    t.write_text(json.dumps(o,ensure_ascii=False),encoding='utf8')
    t.replace(f)
def link(f,src):
    assert src.exists()
    if not f.exists():f.symlink_to(src.resolve())
    assert f.resolve()==src.resolve()
def manifest():
    DATA.mkdir(exist_ok=True,parents=True)
    for name in ('bank148','bank148.json','speed152.json'):
        if (M/name).exists():link(P/name,M/name)
    base=M/'dense158/manifest159.json'
    recover=get(M/'round180recovery/pool-next180.json')
    assert recover['summary']['parent_manifest_sha']==hashlib.sha256(base.read_bytes()).hexdigest()
    src=get(base)
    plus=recover['additions']
    allrows=src+plus
    assert len(src)==390 and len(plus)==28 and len({r['key'] for r in allrows})==418
    roots=[M/'dense158']*390+[M/'round173/newpool173']*9+[M/'round180recovery/newpool180']*19
    for row,root in zip(allrows,roots):
        key=row['key']
        assert key==Path(key).name and (root/key/'rgb.npy').is_file() and (root/key/'q.npy').is_file()
        link(DATA/key,root/key)
    emit(DATA/'manifest159.json',allrows)
    return allrows
def guide():
    # In the isolated reader only, calculate the length from the assembled bank.
    code=(T/'guide174.py').read_text()
    old='assert len(n)==156477 and n.min()>0 and n.max()==H'
    new='assert len(n)==len(cells) and n.min()>0 and n.max()==H'
    assert code.count(old)==1
    body=code.replace(old,new)
    compile(body,'guide174.py','exec')
    (D/'guide174.py').write_text(body)
def verify():
    import train142, numpy as np
    sys.path.insert(0,str(D))
    import guide174 as guide
    from omegaconf import OmegaConf
    from run152 import JOBS
    import style_data152 as ds
    import torch
    torch.set_num_threads(1)
    assert Path(ds.__file__).resolve().parent==T
    assert Path(guide.__file__).resolve().parent==D
    cfg=OmegaConf.load(sorted((JOBS/'gar174-one/launches').glob('*/size_ranking.yaml'))[0])
    cfg=ds.configure(cfg,P)
    assert not cfg.actor.fill159 and int(cfg.actor.global_batch_size)==32
    core=ds.metadata(cfg)
    rows=ds.read(cfg);table=ds.table(rows)
    assert rows==core.info and len(table)+ds.NEW==len(core.priority)==160653
    assert ds.table(rows[:-28])==table[:len(table)-4176]
    source=ds.Sources(DATA,rows,table,None)
    first=len(table)-4176; key0=ds.NEW+first
    assert key0==156477
    channels=ds.channel_index(core)
    assert (channels[key0:]==9).all()
    hits=valid=0
    for j,row in enumerate(rows[-28:],390):
        assert row['style']=='recovery' and row['cut']==0
        q=np.load(DATA/row['key']/'q.npy',mmap_mode='r')
        rgb=np.load(DATA/row['key']/'rgb.npy',mmap_mode='r')
        assert rgb.shape==(row['n'],3,240,320,3)
        for pos,t in enumerate(row['starts']):
            i=first+hits;h=min(100,row['stop']-t)
            assert table[i]==(j,pos,0)
            sample=source[i+ds.RAW]
            assert sample['prompt']==row['text'] and np.array_equal(sample['observation.state'].numpy(),q[t])
            actions=sample['action'].numpy()
            assert np.array_equal(actions[:h],q[t+1:t+1+h]) and (actions[h:]==q[-1]).all()
            assert h==core.catalog[1][key0+hits]
            assert not core.catalog[0][key0+hits,h:].any()
            for v,name in enumerate(('cam_high','cam_left_wrist','cam_right_wrist')):
                assert tuple(sample['observation.images.'+name].shape)==(3,240,320)
                if not pos:assert np.array_equal((sample['observation.images.'+name].numpy()*255).round().astype('u1').transpose(1,2,0),rgb[t,v])
            hits+=1;valid+=h
    assert hits==4176 and valid==304327
    # Replay the actual sampler and count coverage across the combined stream.
    draws=[core.index(i)for i in range(96000)]
    extra=[k for k in draws if k>=key0]
    seen=Counter(rows[table[k-ds.NEW][0]]['key']for k in extra)
    assert len(seen)==28
    result=dict(episodes=526,starts=120255,recovery_episodes=106,old_reader_rows=key0,
         new_reader_rows=len(core.priority),old_lookup_unchanged=True,added_episodes=len(seen),
         added_windows=hits,added_valid_action_positions=valid,new_recoveries_sampled=len(extra),
         sampled_by_episode=dict(seen),samples=len(draws),channel_counts=np.bincount(channels[draws],minlength=11).tolist(),
         manifest_sha=cfg.actor.dataset152,serialized_views=len(table),
         config=dict(retry_root148='round181order/pool526',reader='style_data152',guide='guide174.py',rebuild_cache=True))
    emit(D/'pool181.json',result)
    emit(D/'next.json',dict(default='pool526',status='reader_verified',**result))
    print(hits,valid,len(seen),len(extra),flush=True)
if __name__=='__main__':
    os.nice(7)
    sys.path.insert(0,str(M))
    if len(sys.argv)>1:verify()
    else:
        manifest();guide()
        from run152 import PY,env,B
        settings=dict(env(T),CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none',VK_DRIVER_FILES='/dev/null',
                      OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        subprocess.run([PY,'-Bu',__file__,'verify'],cwd=B,env=settings,check=True)
