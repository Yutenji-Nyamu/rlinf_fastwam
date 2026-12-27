"""Counterfactual follow replay on CPU with saved raw predictions for every endpoint."""
from pairs182 import *
import fcntl
sys.path.insert(0,str(M))
from run152 import JOBS

def run(checkpoint,out,mode,probe=False):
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
        cfg.openpi.action_horizon=cfg.openpi.action_chunk=H
    cfg.num_action_chunks=H
    net=get_model(cfg)
    assert net.config.action_chunk==net.config.action_horizon==H
    install(net)
    load_policy_prompts(net,resolve_policy(checkpoint)[1])
    net.to('cpu').requires_grad_(False).eval()
    assert net.gar_mask_proj.weight.count_nonzero().item()
    report=[];traces={}
    with torch.inference_mode():
        seen=set()
        for ref,j,arm,rgb,state,paths in cases(mode):
            name=ref['name']
            if probe and (ref['stage']in seen or len(seen)>=3):
                if len(seen)>=3:break
                continue
            seen.add(ref['stage'])
            x=dict(main_images=torch.from_numpy(rgb[0:1]),wrist_images=torch.from_numpy(rgb[None,1:]),
                   states=torch.from_numpy(state[None]),task_descriptions=[ref['text']],extra_view_images=None)
            obs=Observation.from_dict(net.precision_processor(net.input_transform(net.obs_processor(x),transpose=False)))
            images,masks,tokens,tm,s=net._preprocess_observation(obs,train=False)
            _,pad,kv=net._build_prefix_cache(images,masks,tokens,tm)
            noise=torch.randn((1,H,32),generator=torch.Generator().manual_seed(143),dtype=torch.float32)
            pred={}
            # One diagnostic axis. Keep the style and all inputs except numeric guidance identical.
            empty=torch.zeros((1,H,14),dtype=torch.bool)
            blank=render(net,s,pad,kv,noise,empty.float(),empty)
            free=net.output_transform({'actions':blank,'state':obs.state})['actions'][0].cpu().numpy()[:H,:14].copy()
            traces[name+'-free']=free
            for level,y in paths.items():
                goal=np.zeros((1,H,14),np.float32)
                bits=torch.zeros(goal.shape,dtype=torch.bool)
                bits[0,j,arm]=True;goal[0,j,arm]=y[j,arm]
                target=torch.as_tensor(norm({'actions':goal})['actions'],dtype=torch.float32)
                a=render(net,s,pad,kv,noise,target,bits)
                pred[level]=net.output_transform({'actions':a,'state':obs.state})['actions'][0].cpu().numpy()[:H,:14].copy()
                traces[name+'-'+str(level)]=pred[level]
                assert np.isfinite(pred[level]).all()
            cfg_error={}
            for w in (0.,1.,1.25):
                pair=[guided(free,pred[k],w)[j,arm]-paths[k][j,arm] for k in (0,1)]
                cfg_error[str(w)]=float(np.rad2deg(np.sqrt(np.mean(np.square(pair)))))
            size=min(map(len,paths.values()))
            delta=paths[1][:size,arm]-paths[0][:size,arm]
            change=pred[1][:size,arm]-pred[0][:size,arm]
            other=np.arange(size)!=j
            u=projection(change[j],delta[j])
            response=dict(ref,cfg_rmse=cfg_error,
                goal_gap_deg=float(np.rad2deg(abs(delta[j]).max())),gain=u,
                outside=projection(change[other],delta[other]),
                rmse_deg=float(np.rad2deg(np.sqrt(np.mean([(pred[k][j,arm]-paths[k][j,arm])**2 for k in (0,1)])))),
                response={str(k):projection(v[j,arm]-pred[0][j,arm],delta[j]) for k,v in pred.items()})
            if 'order' in ref['stage']:
                # Did the *other* arm move with the change of plan?
                dual=slice(7,13)if arm.start==0 else slice(0,6)
                diff=paths[1][:size,dual]-paths[0][:size,dual]
                response['other_arm_gain']=projection(pred[1][:size,dual]-pred[0][:size,dual],diff)if abs(diff).max()>.01 else None
                # Timing observable directly in proposed joint actions, not task success.
                def timing(y):
                    def passed(seq,x):
                        hits=np.flatnonzero(seq<x);return int(hits[0]+1)if len(hits)else None
                    return dict(first_close=[passed(y[:size,c],.5) for c in (6,13)],first_open=[passed(-y[:size,c],-.8) for c in (6,13)])
                response['modes']={str(k):dict(truth=timing(paths[k]),generated=timing(pred[k])) for k in (0,1)}
            report.append(response)
            if len(report)%10==1:print('done',len(report),name,round(u,3),flush=True)
    by={}
    for stage in sorted({r['stage']for r in report}|{'all'}):
        rows=[r for r in report if stage in ('all',r['stage'])]
        by[stage]=dict(groups=len(rows),same_direction=sum(r['gain']>0 for r in rows),
                      **{k:round(float(np.median([r[k]for r in rows])),5)for k in ('gain','outside','rmse_deg','goal_gap_deg')})
    assert len(report)==(3 if probe else read(out.parent/'cases.json')['groups'])
    np.savez_compressed(out.with_suffix('.npz'),**traces)
    temp=out.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(model=checkpoint.parents[1].name,step=checkpoint.name,groups=len(report),
        probes=len(traces),quarter_holdouts=sum(k.endswith(('-0.25','-0.75'))for k in traces),summary=by,rows=report)))
    temp.replace(out)
    print('Completed',checkpoint,len(report),len(traces),flush=True)

def launch(checkpoint,out,mode,probe=False):
    parts=[G/'eval182ext',G/'native141',B/'ops',B/'inference',B/'training',B/'rlinf',
           B/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar']
    env={**os.environ,'PYTHONPATH':os.pathsep.join(map(str,parts)),'CUDA_VISIBLE_DEVICES':'','JAX_PLATFORMS':'cpu',
         'OMP_NUM_THREADS':'5','MKL_NUM_THREADS':'5','OPENBLAS_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false',
         'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','USE_TF':'0'}
    py=Path.home()/'venvs/rlinf-7d07-openpi-robotwin/bin/python'
    subprocess.run([py,'-Bu',__file__,'one',checkpoint,out,mode,str(int(probe))],cwd=B,env=env,check=True)
def main(mode):
    assert mode in ('single','joint','probe')
    folder=W/mode/'follow';folder.mkdir(parents=True,exist_ok=True)
    with (folder/'run.lock').open('a+')as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if mode!='probe'and(folder/'done.json').is_file():return
        if mode=='probe':
            launch(JOBS/'gar174-one/checkpoints/global_step_90000',folder/'sample.json','single',True)
            return
        job=JOBS/('gar182-five' if mode=='joint'else 'gar182-drawer')
        meta=read(job/'retention118.json')
        from budget182 import length
        assert meta['latest']==length(mode)
        repo=check(mode,False);write(folder/'cases.json',repo)
        expected=repo['groups']
        def evaluate(step):
            out=folder/f'{step}.json'
            if not out.is_file()or not out.with_suffix('.npz').is_file():
                launch(job/'checkpoints'/f'global_step_{step}',out,mode)
            result=read(out)
            assert result['groups']==expected and result['probes']==repo['outputs']
        from concurrent.futures import ThreadPoolExecutor
        steps=list(dict.fromkeys(meta['evaluation']))
        # Each checkpoint has its own CPU model, noise generator and pair of output files.
        free=next(int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
        workers=3 if mode=='joint' and free>=192*1024**2 else 1
        print('follow CPU workers',workers,steps,flush=True)
        with ThreadPoolExecutor(workers)as pool:list(pool.map(evaluate,steps))
        write(folder/'done.json',dict(at=time.time(),checkpoints=meta['evaluation'],groups=expected,
              outputs_per_ckpt=repo['outputs']))
if __name__=='__main__':
    if sys.argv[1]=='one':
        run(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],bool(int(sys.argv[5])))
    else:main(sys.argv[1])
