"""Measure conditional response at one fixed observation, identical noise and identical goal slot."""
from pathlib import Path
import numpy as np
import json,os,sys,time
M=Path(__file__).resolve().parent
G=M.parent
W=G/'handoff174'
D=M/'dense158'
def read(p):return json.loads(p.read_bytes())
def cases():
    sets={}
    for row in read(D/'manifest.json'):
        if row['style']=='follow':sets.setdefault(row['group'],[]).append(row)
    assert len(sets)==93
    for name,rows in sets.items():
        ref=rows[0]
        goal=ref['goals'][0]
        arm=slice(ref['col'],ref['col']+6)
        for distance,t in (('near',ref['anchor']),('far',ref['anchor']-50)):
            if t<ref['starts'][0]:continue
            slot=goal-t-1
            assert 0<=slot<100
            paths={}
            for i,r in enumerate(rows):
                q=np.load(D/'state'/(r['key']+'.npy'))
                view=np.load(D/r['key']/'rgb.npy',mmap_mode='r')[t]
                if not i:state=q[t];rgb=view.copy()
                assert np.array_equal(view,rgb) and np.array_equal(state,q[t])
                paths[r['branch']]=q[t+1:min(t+101,r['stop']+1)]
            for u in (.25,.75):
                f=M/'interval157'/(name+'-'+str(u)+'.npy')
                if f.is_file():
                    result=read(f.with_suffix('.json'))
                    assert result['success'] and result['settled'] and result['same_state']
                    q=np.load(f)
                    assert np.array_equal(q[t],state)
                    paths[u]=q[t+1:t+101]
            assert 0 in paths and 1 in paths
            yield name+'-'+distance,dict(ref,stage=distance+'-'+ref['stage']),slot,arm,rgb,state,paths
def projection(delta,target):
    y=target.astype(float).ravel()
    return float(delta.ravel()@y/max(y@y,1.e-12))
def run(checkpoint,out):
    import torch
    from openpi.models.model import Observation
    from omegaconf import OmegaConf
    from rlinf.models.embodiment.openpi import get_model
    from size_prompts import resolve_policy,load_policy_prompts
    from visible140 import install,render
    import gar_policy119 as policy
    assert not torch.cuda.is_available()
    torch.set_num_threads(5);torch.set_num_interop_threads(1)
    torch.manual_seed(150);os.environ['GAR_BUDGET']='4'
    norm=policy.configure(checkpoint)
    from omegaconf import open_dict
    cfg=OmegaConf.load(policy.B/'training/config/sidney_sft_base.yaml').actor.model
    with open_dict(cfg.openpi):
        cfg.openpi.action_horizon=cfg.openpi.action_chunk=100
    cfg.num_action_chunks=100
    net=get_model(cfg)
    assert net.config.action_chunk==net.config.action_horizon==100
    install(net)
    load_policy_prompts(net,resolve_policy(checkpoint)[1])
    net.to('cpu').requires_grad_(False).eval()
    assert net.gar_mask_proj.weight.count_nonzero().item()
    report=[];traces={}
    with torch.inference_mode():
        for name,ref,j,arm,rgb,state,paths in cases():
            x=dict(main_images=torch.from_numpy(rgb[0:1]),wrist_images=torch.from_numpy(rgb[None,1:]),
                   states=torch.from_numpy(state[None]),task_descriptions=[ref['text']],extra_view_images=None)
            obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(x),transpose=False)))
            images,masks,tokens,tm,s=net._preprocess_observation(obs,train=False)
            _,pad,kv=net._build_prefix_cache(images,masks,tokens,tm)
            noise=torch.randn((1,100,32),generator=torch.Generator().manual_seed(143),dtype=torch.float32)
            pred={}
            # One diagnostic axis. Keep the style and all inputs except numeric guidance identical.
            empty=torch.zeros((1,100,14),dtype=torch.bool)
            blank=render(net,s,pad,kv,noise,empty.float(),empty)
            free=net.output_transform({'actions':blank,'state':obs.state})['actions'][0].cpu().numpy()[:100,:14].copy()
            traces[name+'-free']=free
            for level,y in paths.items():
                goal=np.zeros((1,100,14),np.float32)
                bits=torch.zeros(goal.shape,dtype=torch.bool)
                bits[0,j,arm]=True;goal[0,j,arm]=y[j,arm]
                target=torch.as_tensor(norm({'actions':goal})['actions'],dtype=torch.float32)
                a=render(net,s,pad,kv,noise,target,bits)
                pred[level]=net.output_transform({'actions':a,'state':obs.state})['actions'][0].cpu().numpy()[:100,:14].copy()
                traces[name+'-'+str(level)]=pred[level]
                assert np.isfinite(pred[level]).all()
            from guide174 import guided
            cfg_error={}
            for w in (0.,1.,1.25):
                pair=[guided(free,pred[k],w)[j,arm]-paths[k][j,arm] for k in (0,1)]
                cfg_error[str(w)]=float(np.rad2deg(np.sqrt(np.mean(np.square(pair)))))
            size=min(map(len,paths.values()))
            delta=paths[1][:size,arm]-paths[0][:size,arm]
            change=pred[1][:size,arm]-pred[0][:size,arm]
            other=np.arange(size)!=j
            u=projection(change[j],delta[j])
            response=dict(name=name,cfg_rmse=cfg_error,stage=ref['stage'],slot=j+1,
                goal_gap_deg=float(np.rad2deg(abs(delta[j]).max())),gain=u,
                outside=projection(change[other],delta[other]),
                rmse_deg=float(np.rad2deg(np.sqrt(np.mean([(pred[k][j,arm]-paths[k][j,arm])**2 for k in (0,1)])))),
                response={str(k):projection(v[j,arm]-pred[0][j,arm],delta[j]) for k,v in pred.items()})
            report.append(response)
            if len(report)%10==1:print('done',len(report),name,round(u,3),flush=True)
    by={}
    for stage in sorted({r['stage']for r in report}|{'all'}):
        rows=[r for r in report if stage in ('all',r['stage'])]
        by[stage]=dict(groups=len(rows),same_direction=sum(r['gain']>0 for r in rows),
                      **{k:round(float(np.median([r[k]for r in rows])),5)for k in ('gain','outside','rmse_deg','goal_gap_deg')})
    assert len(report)==163
    np.savez_compressed(out.with_suffix('.npz'),**traces)
    temp=out.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(model=checkpoint.parents[1].name,step=checkpoint.name,groups=len(report),
        probes=len(traces),quarter_holdouts=sum(k.endswith(('-0.25','-0.75'))for k in traces),summary=by,rows=report)))
    temp.replace(out)
    print(by,flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
