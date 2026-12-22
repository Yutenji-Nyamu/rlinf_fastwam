"""Change only the supplied targets, never execute any of the swapped commands."""
from fit146 import (Path, sys, os, json, torch, old, get_model, OmegaConf, install,
                    load_policy_prompts, resolve_policy, readroot, evaluated, predict, np)

def main(folder,model,dst):
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_available() and model.name=='global_step_48000'
    os.environ['GAR_BUDGET']='4'
    norm=old.configure(model)
    net=get_model(OmegaConf.load(old.B/'training/config/sidney_sft_base.yaml').actor.model)
    install(net)
    load_policy_prompts(net,resolve_policy(model)[1])
    net.to('cpu').requires_grad_(False).eval()
    data=folder.parent/'recovery142/teachers'
    seen=[readroot(data,i)for i in (0,1,8,12)]
    tested=[evaluated(folder,seed,t) for seed,t in ((1681,100),(1242,400),(1490,250),(1895,100))]
    results=[]
    old_results=json.loads((dst.parent/'fit146.json').read_bytes())
    with torch.inference_mode():
        for n,record in enumerate(seen+tested):
            other=(tested+seen)[n]
            assert record[4][0,11,6]==other[4][0,11,6]==1 and np.array_equal(record[5],other[5])
            swapped=record[:4]+other[4:6]+record[6:]
            sample=predict(net,norm,swapped)
            source=list(old_results)[n]
            assert sample['raw']==old_results[source]['raw']
            results.append(dict(input=source,goals=list(old_results)[(n+4)%8],
                                match=[x[1] for x in old_results[source]['hint']],
                                swapped=[x[1]for x in sample['hint']]))
            print(results[-1],flush=True)
    dst.write_text(json.dumps(results,indent=1))

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
