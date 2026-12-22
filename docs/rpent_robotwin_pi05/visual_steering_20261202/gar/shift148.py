"""Factor a failed generalization at fixed initial seed. Synthetic pairings are never executed or trained."""
from fit146 import Path, sys, os, json, torch, old, get_model, OmegaConf, install
from fit146 import load_policy_prompts, resolve_policy, readroot, predict, np

def main(sel,cp,out):
    assert not torch.cuda.is_available() and cp.name=='global_step_48000'
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    os.environ['GAR_BUDGET']='4'
    norm=old.configure(cp)
    net=get_model(OmegaConf.load(old.B/'training/config/sidney_sft_base.yaml').actor.model)
    install(net)
    load_policy_prompts(net,resolve_policy(cp)[1])
    net.to('cpu').requires_grad_(False).eval()
    root=sel.parent/'recovery142'
    fields=json.loads((root/'route142_index.json').read_bytes())['rows']
    seen={fields[i]['seed']:i for i in (0,1,8,12)}
    log={}
    with torch.inference_mode():
        for r in json.loads((out.parent/'bank148.json').read_bytes())['rows']:
            seed=r['seed']
            if seed not in seen:continue
            i=seen[seed]
            train=readroot(root/'teachers',i)
            with np.load(out.parent/'bank148'/(r['key']+'.npz'),allow_pickle=False)as a:
                rgb,gt,state=a['rgb'],a['actions'],a['state']
                bits=train[5]
                hint=np.where(bits,gt[None],np.float32(0.))
                assert hint[0,11,6]>.999 and bits.sum()==13
                fresh=(rgb[0],rgb[1:],state,str(a['task']),hint,bits,gt)
            report=dict(seed=seed,train=fields[i]['trace'],old_step=fields[i]['cut'],new=r['key'],
                        same_text=train[3]==fresh[3],new_step=100,tests={})
            print(seed,'paired',report['same_text'],flush=True)
            # All tests keep the same guidance, same noise and same task description.
            for label,indices in [('new',()),('head',(0,)),('wrists',(1,)),('state',(2,)),
                                  ('all_rgb',(0,1)),('all_obs',(0,1,2)),('all_old',(0,1,2,3))]:
                if report['same_text'] and label=='all_old':continue
                item=tuple(train[j]if j in indices else fresh[j] for j in range(len(train)))
                result=predict(net,norm,item)
                report['tests'][label]=dict(initial=result['initial'],**{
                     k:[x[1] for x in result[k]] for k in ['raw','hint']})
                print(seed,label,report['tests'][label]['hint'],flush=True)
            log[seed]=report
    assert len(log)==3
    out.write_text(json.dumps(log,indent=1)+'\n')

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
