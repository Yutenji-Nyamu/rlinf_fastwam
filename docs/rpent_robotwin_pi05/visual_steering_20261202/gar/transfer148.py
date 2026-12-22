"""Does the 48k model open for unseen states given the teacher's exact joint targets?"""
from fit146 import predict,load_policy_prompts,resolve_policy,install,get_model,old,OmegaConf
import hashlib,os,sys,json
from pathlib import Path
import torch,numpy as np

def main(root,cp,dst):
    assert not torch.cuda.is_available() and cp.name=='global_step_48000'
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    os.environ['GAR_BUDGET']='4'
    torch.manual_seed(146)
    norm=old.configure(cp)
    net=get_model(OmegaConf.load(old.B/'training/config/sidney_sft_base.yaml').actor.model)
    install(net)
    load_policy_prompts(net,resolve_policy(cp)[1])
    net.to('cpu').requires_grad_(False).eval()
    rows={}
    info=json.loads((dst.parent/'bank148.json').read_bytes())
    with torch.inference_mode():
        for r in info['rows']:
            f=dst.parent/'bank148'/(r['key']+'.npz')
            assert r['seed'] not in info['heldout']
            assert hashlib.sha256(f.read_bytes()).hexdigest()==r['sha256']
            with np.load(f,allow_pickle=False)as x:
                rgb,gt,state=x['rgb'],x['actions'],x['state']
                bits=np.zeros((1,50,14),dtype=bool)
                bits[0,11,6]=True
                bits[0,[23,39],:6]=True
                hint=np.where(bits,gt[None],np.float32(0.))
                assert hint[0,11,6]>.999 and bits.sum()==13
                rows[r['key']]=predict(net,norm,(rgb[0],rgb[1:],state,str(x['task']),hint,bits,gt))
                print('CHECK',r['key'],np.median([u[1]for u in rows[r['key']]['hint']]),flush=True)
    assert len(rows)==12
    dst.write_text(json.dumps(rows,indent=1)+'\n')
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
