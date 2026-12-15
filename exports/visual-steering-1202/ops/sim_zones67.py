"""Visible object masks for counterfactual tests, using the same world poses as the render."""
from pathlib import Path
import numpy as np,json,cv2
from scipy.spatial.transform import Rotation
from sim_atlas66 import zbuf

def zones(root):
    folder=root.parent/'accel61/policy3/0/case/worker'
    links=json.loads((folder/'layout7/links.json').read_bytes())['links']
    print(links[:5])
    g=dict(np.load(folder/'layout7/meshes.npz'))
    for tick in [550,600]:
        p=dict(np.load(folder/f'input{tick}.npz'))
        view=p['view'][3]
        pose=p['physics7']
        h,w=p['main'][7].shape[:2]
        tag=np.full((h,w),-1,'i')
        d=np.full(tag.shape,1.e4,'f')
        for k,r in enumerate(pose):
            v=g['v'+str(k)]
            x=(v@Rotation.from_quat(r[3:]).as_matrix().T+(r[:3]-view[:3]))@Rotation.from_quat(view[[4,5,6,3]]).as_matrix()
            x[:,2]*=-1
            x[:,:2]=x[:,:2]*[288.13254,-288.13254]/np.maximum(x[:,2:],1e-7)+[w*.5-.5,h*.5-.5]
            zbuf(x,g['f'+str(k)].astype('i'),d,tag,k)
        groups={f'bottle{k}':tag==k for k,l in enumerate(links) if '/bottle/' in l}
        assert len(groups)==4
        for key in ['robot0','robot1','dustbin']:
            groups[key]=np.isin(tag,[k for k,l in enumerate(links) if '/'+key+'/' in l])
        groups['bottles']=np.logical_or.reduce([m for k,m in groups.items() if k.startswith('bottle')])
        groups['leftbg']=(tag<0)&(np.arange(w)<w//2)
        groups['rightbg']=(tag<0)&(np.arange(w)>=w//2)
        groups['foreground']=tag>=0
        groups['edge']=cv2.dilate((tag>=0).astype('uint8'),np.ones((11,11),'uint8')).astype(bool)&(tag<0)
        print(tick,{k:int(v.sum())for k,v in groups.items()})
        np.savez_compressed(root/f'zone{tick}.npz',**groups)
        syn=np.load(root.parent/f'accel65/filtered-uv-{tick}.npy')
        original=p['main'][7]
        for key,image in [('native',original),('synth',syn),('objects',np.where((tag>=0)[...,None],original,original//5)),('diff',np.clip(abs(syn.astype('i')-original)*4,0,255).astype('uint8'))]:
            cv2.imwrite(str(root/f'{key}{tick}.png'),image[:,:,::-1])
if __name__=='__main__':
    import sys
    zones(Path(sys.argv[1]))
