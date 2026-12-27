"""Forward-only compatibility tests on a measured RT2 demonstration."""
import numpy as np
import torch
import sys,os,json
from pathlib import Path
from orapolicy import Inputs,load_weights,cropped_logits,predict,absolute
from readout import forced,Readout,Correction
@torch.inference_mode()
def test(root,episode,reboot):
    meta=json.loads((episode/'result.json').read_bytes())
    z=np.load(episode/'labels.npz');frames=z['images'];tcp=z['states'];y=z['ids']
    other=np.load(reboot/'obs000.npz')
    print('same initial observation',np.mean(abs(np.subtract(frames[0],other['rgb'],dtype=float))),np.max(abs(tcp[0]-other['tcp'])))
    pi=Inputs(root)
    poses=absolute(tcp)
    stats=pi.codec.stats['state']
    frac=((poses<stats['q01']) | (poses>stats['q99'])).mean(0)
    print('samples out of central 98%',np.round(frac,3),'initial',np.round(poses[0],3))
    net=cropped_logits(load_weights(root,'cpu'),pi.base).requires_grad_(False)
    head=net.lm_head
    # No optimizer, only check a null residual on the frozen action head.
    zero=Readout(head,Correction(head.weight.shape[1],128)).eval()
    for i in [0,11,29,45,51]:
        obs=pi.encode(frames[i],tcp[i],meta['bank_text'])
        original,s=predict(net,obs,pi.base,'cpu')
        h=forced(net,obs,original,pi.base,'cpu')
        logged=zero(h).numpy()
        teacher=forced(net,obs,y[i],pi.base,'cpu')
        decoded=pi.raw(tcp[i],y[i])
        err=float(np.linalg.norm(decoded[...,:3]-z['target'][i,...,:3],axis=-1).max())
        print('window',i,'same',int(np.sum(logged.argmax(1)==original)),'of',len(original),'max gap',float(np.max(np.abs(logged-s))),'target',y[i].tolist(),'shape',tuple(teacher.shape),'recovered err',err,flush=True)
        assert np.isfinite(teacher.numpy(force=True) if teacher.dtype==torch.float32 else teacher.float().numpy()).all()
        assert np.allclose(err,np.max(z['error'][i]),atol=1e-6)
        assert torch.equal(zero(h),head(h).float()) and torch.equal(teacher[:1],h[:1])
    print('OK forward only')
if __name__=='__main__':test(*map(Path,sys.argv[1:]))
