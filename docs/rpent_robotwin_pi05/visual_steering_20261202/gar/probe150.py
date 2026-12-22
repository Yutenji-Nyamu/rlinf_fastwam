"""Identical observations and noise. Score actual network values before execution."""
import os,sys,json
from pathlib import Path
import numpy as np, torch
from openpi.models.model import Observation
from omegaconf import OmegaConf
from rlinf.models.embodiment.openpi import get_model
from size_prompts import resolve_policy, load_policy_prompts
from visible140 import install,render
from dist140 import predict_once
from raw150 import adapt_raw
import gar_policy119 as policy
here=Path(__file__).resolve().parent
root=here.parent
def read(x):return json.loads(x.read_bytes())
def probe(raw,shift=False,linked=False):
    old=root/'one-selection143'
    data={s['mode']:old/'rollouts'/s['label']/'formal/A' for s in read(old/'candidates-all.json') if s['step']==48000}
    cp=Path(read(root/'finished.json')['raw'])
    if raw:adapt_raw(policy)
    else:cp=cp.parents[2]/'gar143-one/checkpoints/global_step_48000'
    assert not torch.cuda.is_available()
    torch.set_num_threads(5);torch.set_num_interop_threads(1)
    torch.manual_seed(150)
    os.environ['GAR_BUDGET']='4'
    norm=policy.configure(cp)
    net=get_model(OmegaConf.load(policy.B/'training/config/sidney_sft_base.yaml').actor.model)
    if not raw:install(net)
    load_policy_prompts(net,resolve_policy(cp)[1])
    if raw:install(net)
    net.to('cpu').requires_grad_(False).eval()
    assert (net.gar_mask_proj.weight.count_nonzero().item()==0)==raw
    todo=[('guided-k4',k,0) for k in (61,281,553,572,871,1242,1323,1490,1519,1681,1692,1891,1895)]
    todo+=[('reactive',k,t) for k,t in [(1681,100),(1242,400),(1490,250),(1895,100),(572,241)]]
    if linked:todo=todo[:13]
    cases=[]
    with torch.inference_mode():
        for mode,k,t in todo:
            folder=data[mode]/f'seed-{k}'
            c=next(x for x in map(json.loads,(folder/'chunks.jsonl').read_bytes().splitlines()) if x['start']==t)
            y,m,_=policy.unpack([dict(task='put_object_cabinet',gar=c['gar'])])
            with np.load(folder/f'input-{t:04d}.npz',allow_pickle=False)as f:
                a=lambda key:torch.from_numpy(f[key])[None]
                inputs=dict(main_images=a('model_head'),wrist_images=a('wrists'),states=a('state'),
                            task_descriptions=[c['instruction']],extra_view_images=None)
            obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(inputs),transpose=False)))
            images,masks,tokens,tm,state=net._preprocess_observation(obs,train=False)
            _,pad,kv=net._build_prefix_cache(images,masks,tokens,tm)
            goal=torch.as_tensor(norm({'actions':y})['actions'],dtype=torch.float32)
            bits=torch.as_tensor(m)
            assert bits.any()
            for rng in ((143,) if linked else (143,146,1207)):
                z=torch.randn((1,50,32),generator=torch.Generator().manual_seed(rng),dtype=torch.float32)
                def infer(b):
                    u=render(net,state,pad,kv,z,goal,b)
                    if raw and rng==143:
                        v=z.clone();v[...,:14]=torch.where(b,goal,z[...,:14])
                        assert torch.equal(u,predict_once(net,state,pad,kv,v))
                    return net.output_transform({'actions':u,'state':obs.state})['actions'][0].cpu().numpy()[:50,:14]
                if linked:
                    # Move every left wrist target in this approach together, then vary only the marker.
                    assert mode=='guided-k4'
                    j=next(g for g in c['gar']['goals']if g['role']=='pick')['slot']-1
                    ix=np.flatnonzero(m[0,:,5])
                    assert j in ix and len(ix)>=2
                    row=dict(seed=k,slots=[int(i)+1 for i in ix])
                    arms=[]
                    for offset in (-5,5):
                        targets=y.copy()
                        targets[0,ix,5]+=np.deg2rad(offset)
                        goal=torch.as_tensor(norm({'actions':targets})['actions'],dtype=torch.float32)
                        out=infer(bits)
                        assert np.isfinite(out).all()
                        arms.append((float(goal[0,j,5]),float(np.degrees(out[j,5])),out))
                    row.update(normalized=round(arms[1][0]-arms[0][0],6),
                               response_deg=round(arms[1][1]-arms[0][1],6),
                               peak_deg=round(float(np.max(np.abs(np.degrees(arms[1][2][:,5]-arms[0][2][:,5])))),6))
                    assert row['normalized']>0
                    goal=torch.as_tensor(norm({'actions':y.copy()})['actions'],dtype=torch.float32)
                    mark=infer(bits)
                    placed=z.clone();placed[...,:14]=torch.where(bits,goal,z[...,:14])
                    v=predict_once(net,state,pad,kv,placed)
                    no_mark=net.output_transform({'actions':v,'state':obs.state})['actions'][0].cpu().numpy()[:50,:14]
                    row['marker_deg']=round(float(np.degrees(mark[j,5]-no_mark[j,5])),6)
                    if raw:assert np.array_equal(mark,no_mark)
                    cases.append(row)
                    continue
                if shift:
                    # Keep mask, observation and noise fixed. Vary only one scalar of a clean target.
                    a0=y.copy();a1=y.copy()
                    if mode=='guided-k4':
                        j=next(g for g in c['gar']['goals']if g['role']=='pick')['slot']-1
                        col,unit,test,span=5,'degree','pick',np.deg2rad(10.)
                        a0[0,j,col]-=span/2
                        a1[0,j,col]+=span/2
                    else:
                        j=0 if k==572 else 11
                        col,unit,test,span=6,'pp','release' if j==0 else 'retry',1.
                        a0[0,j,col]=0.
                        assert a1[0,j,col]==1.
                    assert m[0,j,col]
                    outs=[]
                    for action in [a0,a1]:
                        goal=torch.as_tensor(norm({'actions':action})['actions'],dtype=torch.float32)
                        out=infer(bits)
                        assert np.isfinite(out).all()
                        outs.append(float(np.degrees(out[j,col])) if col==5 else float(100*out[j,col]))
                    cases.append(dict(seed=k,start=t,rng=rng,test=test,unit=unit,
                                      delta=round(outs[1]-outs[0],6),lo=round(outs[0],6),hi=round(outs[1],6)))
                    continue
                no=infer(torch.zeros_like(bits));yes=infer(bits)
                assert np.isfinite(no).all() and np.isfinite(yes).all()
                r=dict(seed=k,start=t,rng=rng)
                if mode=='guided-k4':
                    pick=next(g for g in c['gar']['goals']if g['role']=='pick')
                    j=pick['slot']-1
                    e=lambda v:round(float(np.abs(np.degrees(v[j,:6]-y[0,j,:6])).mean()),5)
                    r.update(test='pick',autonomous=e(no),guided=e(yes),unit='deg_MAE')
                else:
                    j=0 if k==572 else 11
                    assert y[0,j,6]==1 and m[0,j,6]
                    r.update(test='release' if j==0 else 'retry',autonomous=round(float(100*no[j,6]),4),
                             guided=round(float(100*yes[j,6]),4),unit='percent_open')
                cases.append(r)
            print('paired',raw,k,t,len(cases),flush=True)
    kind='expert' if raw else 'gar'
    if linked:
        assert len(cases)==13
        stats={k:round(float(np.median([abs(x[k]) for x in cases])),6)
               for k in ('normalized','response_deg','peak_deg','marker_deg')}
        print(kind,stats,flush=True)
        (here/(kind+'linked150.json')).write_text(json.dumps(dict(model=kind,rows=cases,medians=stats),indent=1)+'\n')
        return
    assert len(cases)==54
    cols=('lo','hi','delta') if shift else ('autonomous','guided')
    if shift:kind+='shift'
    stat={key:{arm:round(float(np.median([x[arm]for x in cases if x['test']==key])),4)
                   for arm in cols}for key in ['pick','retry','release']}
    print(kind,stat,flush=True)
    (here/(kind+'150.json')).write_text(json.dumps(dict(model=kind,rows=cases,medians=stat),indent=1)+'\n')
if __name__=='__main__':probe(sys.argv[1]=='expert','shift' in sys.argv[2:],'linked' in sys.argv[2:])
