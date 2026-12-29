"""CPU-only X186 full mask census. Run in the deployed xplus186 directory.
CUDA_VISIBLE_DEVICES='' X186_POOLSET=full X186_SEM_RATE=.5 OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 python -B samplinglive186.py --workers 12
Output is JSON on stdout. No files or training state are modified.
"""
import argparse
import hashlib
import json
import os
import multiprocessing as mp
from pathlib import Path
from collections import Counter
import numpy as np
from xdata import Windows,POOL,D,GUIDE_SEED,STEPS,BATCH,SPLIT
import semguide186 as sg
import guide182
from poolplus186 import BASE,E,L,read,sha

STYLES=('normal','fast','careful','lift_high','recovery','follow')
TASKS=('put_object_cabinet','handover_block','place_can_basket','place_cans_plasticbox','scan_object')
KINDS=('full_pose','xyz','rot6d','gripper')
WIDTH=21

def deck():
    global win,lookup,tags,latest
    src=read(D/'sources-run.json')
    code={}
    for f in ('xdata.py','xmodel.py','joint186.py','semguide186.py','guideplan186.py','train185.py','poolplus186.py'):
        code[f]=sha(BASE/f)
        assert src[f]==code[f]
    code['guide182.py']=sha(Path(guide182.__file__))
    assert STEPS==30000 and BATCH==256 and sg.RATE==.5 and SPLIT==(.5,.25,.25)
    meta=read(D/'prepared.json')
    assert meta['variant']=='poolplus186' and meta['draws']==sha(D/'draws.npy')
    gate=read(D/'ready_poolplus.json')
    assert all(sha(D/name)==value for name,value in gate['hashes'].items())
    assert gate['passed'] and gate['new_action_source']=='issued'
    rows=read(POOL/'dense158/manifest159.json')
    history=read(BASE.parents[1]/'train174-32-12/mix143.json')['all']
    legacy=[]
    for i,r in enumerate(history):
        first,last=r['spans'][0]
        info=json.loads((Path(r['root'])/'meta/episodes.jsonl').read_text().splitlines()[r['episode']])
        legacy.append(dict(t=0,style='normal' if i<50 else 'recovery',n=info['length'],
                           starts=range(first,last),source='parquet'))
    assert len(legacy)==108 and len(rows)+108==2923
    rows=legacy+rows
    win=Windows()
    win.semantic186=sg.table(win)
    assert hashlib.sha256(win.semantic186).hexdigest()==gate['semantic_sha256']
    lookup=np.load(D/'lookup.npy',mmap_mode='r')
    ids=win.draws.ravel()
    valid=lookup[:,3]>=0
    ep=lookup[:,0]
    physical=lookup[:,3]
    tags=np.array([6*r['t']+STYLES.index(r['style'])for r in rows],dtype=np.int32)[ep]
    starts=np.asarray([len(r['starts']) for r in rows])
    lengths=np.asarray([r['n'] for r in rows])
    assert np.all(lengths>=starts) and starts.sum()==640086
    assert len(lookup)==846895 and (~valid).sum()==12 and valid[ids].all()
    assert len(win.action)==starts.sum() and len(win.state)==len(lookup)
    assert np.array_equal(np.bincount(ep[valid],weights=1/(1+(tags[valid]%6<4))),starts)
    tagged=np.array([s.startswith('Style: ') for s in read(D/'prompts.json')])[lookup[:,2]]
    freq=np.bincount(ids,minlength=len(lookup))
    x=np.bincount(ep[ids],minlength=len(rows))
    assert np.bincount(tags[ids]//6).tolist()==meta['by_task'] and np.bincount(tags[ids]%6).tolist()==meta['by_category']
    latest=read(D/'run/latest.json')
    assert latest['draws']==meta['draws'] and latest['pool']==meta['variant']
    logged=[json.loads(line)for line in (D/'run/train.jsonl').read_text().splitlines()if line.endswith('}')]
    done=win.draws[:latest['step']].ravel()
    nseen=int(np.sum(done>=L))
    assert any(a['step']==latest['step'] and a['added_through']==nseen for a in logged)
    idset=np.arange(len(rows))
    cens=[]
    for task in range(5):
        by_style=[]
        for st in range(6):
            ix=(tags==task*6+st)&valid
            eps=np.unique(ep[ix])
            assert all(rows[v]['t']==task and rows[v]['style']==STYLES[st] for v in eps)
            by_style.append(dict(episodes=len(eps),recorded_steps=lengths[eps].sum(),starts=starts[eps].sum(),
                planned=x[eps].sum(),drawn_episodes=np.count_nonzero(x[eps]),
                prefix_tagged=freq[ix&tagged].sum(),active_starts=len(np.unique(physical[ix&(freq>0)])),
                follow_groups=len({rows[v]['group']for v in eps}) if st==5 else 0))
        stages=[]
        for i,j in ((0,2713),(2713,2799),(2799,2923)):
            eps=idset[(idset>=i)&(idset<j)&np.asarray([r['t']==task for r in rows])]
            stages.append([len(eps),lengths[eps].sum(),starts[eps].sum(),x[eps].sum()])
        cens.append(dict(task=TASKS[task],styles=by_style,rounds=stages))
    return dict(files=code,draw_sha256=meta['draws'],semantic_sha256=gate['semantic_sha256'],pool=meta['variant'],
                checkpoint=dict(step=latest['step'],added_windows=nseen,new_episodes=len(np.unique(ep[done[done>=L]]))),
                styles=STYLES,rounds=['182','185','186'],round_columns=['episodes','recorded_steps','starts','draws'],
                sources=dict(Counter(r['source']for r in rows)),tasks=cens,recorded_steps=lengths.sum(),
                physical_starts=starts.sum(),index_rows=len(lookup),invalid_rows=(~valid).sum(),active_ids=len(np.unique(ids)),
                valid_window_lengths=np.bincount(win.length[ids],minlength=161).tolist(),
                active_starts=len(np.unique(physical[ids])),probability=guide182.PROB.tolist(),guide_seed=GUIDE_SEED,
                positions=int((win.semantic186[:,:2]==1).sum()),poses=int((win.semantic186[:,:2]==3).sum()),
                jaws=int(win.semantic186[:,2:].sum()),source_labels=gate['new_action_source'])


def budget(step,rank):
    # guide182.choose first generates 16*160*4 float32s. PCG64 yields two per 64-bit word.
    # The skipped values only determine which cells win. Compare K to every real mask below.
    requested=[]
    for j in range(8):
        rng=np.random.default_rng([182,GUIDE_SEED,rank,step*8+j])
        assert isinstance(rng.bit_generator,np.random.PCG64)
        rng.bit_generator.advance(16*160*4//2)
        requested.extend(rng.choice(21,16,p=guide182.PROB))
    return np.array(requested)


def count(lohi):
    lo,hi=lohi
    # Total, five tasks, six categories, semantic-priority and base arms of the mixture, plus new data.
    totals=np.zeros((15,WIDTH*3+24),dtype='int64')
    for step in range(lo,hi):
        for rank in range(2):
            ids,state,actions,m,valid=win.batch(step,rank)
            assert np.array_equal(ids,win.draws[step,rank::2])
            assert np.array_equal(actions[:,0],win.action[win.starts[ids]])
            assert m.shape==(128,160,20)
            c=win.catalog[ids]
            required=c==2
            flags=win.semantic186[np.where(valid,win.starts[ids,None]+win.offsets,0)]*valid[...,None]
            # Split the four event cells into six modalities before counting. A full pose is one group.
            xyz=m[:,:,(0,10)]
            rot=m[:,:,(3,13)]
            jaw=m[:,:,(9,19)]
            kind=xyz.astype('u1')+2*rot
            chosen=np.concatenate([kind>0,jaw],axis=-1)
            assert not chosen[~valid].any() and chosen[required].all()
            assert (kind[required[:,:,:2]]==3).all()
            assert np.array_equal(m, np.concatenate([np.repeat(xyz[:,:,j:j+1],3,2) if i==0 else
                    np.repeat(rot[:,:,j:j+1],6,2) if i==1 else jaw[:,:,j:j+1]
                    for j in (0,1)for i in range(3)],axis=2))
            req=required.sum((1,2))
            order=budget(step,rank)
            capacity=valid.sum(1)*2+((c[:,:,2:]>0)&valid[...,None]).sum((1,2))
            allocated=chosen.sum((1,2))
            assert np.array_equal(allocated,np.minimum(capacity,np.maximum(order,req)))
            fixed=(required[:,:,:2]).sum((1,2))
            ordinary=(chosen&(c==1)).sum((1,2))
            priority=(((kind&flags[:,:,:2])==flags[:,:,:2])&(flags[:,:,:2]>0)).sum((1,2))
            priority+=(jaw&(flags[:,:,2:]>0)).sum((1,2))
            kinds=np.stack([(kind==i).sum((1,2)) for i in (3,1,2)]+[jaw.sum((1,2))],axis=1)
            multi=(kinds>0).sum(1)>1
            times=chosen.any(2).sum(1)
            used=np.random.default_rng([186,GUIDE_SEED,rank,step,2]).random(128)<sg.RATE
            counts=np.column_stack((np.ones(128,int),allocated,times,req,fixed,req-fixed,ordinary,priority,
                    valid.sum(1),kinds,kinds@np.array([9,3,6,1]),multi,allocated>times,order<req,
                    order>capacity,(order==0)&(req>0),req>0,
                    (kinds[:,1]>0)&(kinds[:,1]==allocated),(kinds[:,2]>0)&(kinds[:,2]==allocated),
                    (kinds[:,3]>0)&(kinds[:,3]==allocated),((chosen&(flags>0)).sum((1,2))>0)))
            ix=tags[ids]
            for col,s in ((0,np.zeros(128,int)),(1,ix//6),(6,ix%6),(12,used.astype(int))):
                for h,a in enumerate((order,allocated,times)):
                    freq=np.bincount(WIDTH*s+a,minlength=WIDTH*(s.max()+1)).reshape(-1,WIDTH)
                    totals[col:col+len(freq),h*WIDTH:(h+1)*WIDTH]+=freq
                np.add.at(totals[col:,WIDTH*3:],s,counts)
            new=ids>=L
            for h,a in enumerate((order,allocated,times)):
                totals[14,h*WIDTH:(h+1)*WIDTH]+=np.bincount(a[new],minlength=WIDTH)
            totals[14,WIDTH*3:]+=counts[new].sum(0)
    return totals


def report(args):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    os.nice(12)
    out=deck()
    end=min(STEPS,args.steps)
    blocks=[(j,min(j+100,end))for j in range(0,end,100)]
    with mp.get_context('fork').Pool(args.workers)as p:
        total=sum(p.map(count,blocks,chunksize=1))
    fields='windows groups distinct_frames required required_arm required_jaw selected_catalog1 selected_priority_all_components valid_steps pose xyz rot6d jaw scalar_dimensions mixed_types multi_group_frame raised_by_required short_capped zero_raised required_windows only_xyz only_rot6d only_jaw any_priority'.split()
    assert len(fields)==24
    out['counts']={}
    for name,row in zip(('all',*TASKS,*STYLES,'base_half','priority_half','added'),total):
        value=dict(zip(fields,row[3*WIDTH:]))
        for j,k in enumerate(('raw_hist','groups_hist','frames_hist')):
            value[k]=row[j*WIDTH:(j+1)*WIDTH].tolist()
        out['counts'][name]=value
    out['steps_tested']=end
    print(json.dumps(out,default=int,sort_keys=True,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=30000)
    parser.add_argument('--workers',type=int,default=12)
    report(parser.parse_args())
