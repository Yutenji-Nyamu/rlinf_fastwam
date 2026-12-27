"""Optional open-loop check on real demonstration images. Nothing is fitted here."""
from pathlib import Path
from PIL import Image
import numpy as np
import json
from orapolicy import Inputs,load_weights,cropped_logits,predict
from oracodec import absolute,relative

def diagnose(root,folder,images,dest):
    io=Inputs(root);model=cropped_logits(load_weights(root,'cpu'),io.base)
    source=np.load(folder/'paired/0-reference.npz')
    x=np.load(folder/'inputs/0.npz')
    traj=source['tcp']
    h,w=x['rgb'].shape[1:3]
    rows=[]
    for t in [0,20,35,45,50,65,85,105,115,125,140,150,160,175,190,205,220,235,245,250]:
        if len(traj)<=t+10:continue
        frames=[]
        for name in ['high','left_wrist','right_wrist']:
            p=images/('observation.images.cam_'+name)/'episode_000000'/('frame_%06d.png'%t)
            frames.append(np.asarray(Image.open(p).convert('RGB').resize((w,h),Image.Resampling.BOX)))
        rgb=np.stack(frames)
        if t==0:print('reference difference',np.mean(abs(rgb.astype(float)-x['rgb'])),rgb.shape)
        # Only current observation, state and the task are provided to the policy.
        pose=traj[t];batch=io.encode(rgb,pose,str(x['text']))
        ids,logits=predict(model,batch,io.base,'cpu')
        pred=io.raw(pose,ids)
        target=traj[t+6:t+11]
        truth=io.codec.encode(relative(pose[None,None],target[None]))[0]
        after=io.raw(pose,truth)
        def check(z):
            delta=z[-1,:,:3]-pose[:,:3]
            return dict(mm=(delta*1000).round(1).tolist(),grip=z[-1,:,7].round(3).tolist(),
                        gap=(np.linalg.norm(z[-1,:,:3]-target[-1,:,:3],axis=1)*1000).round(2).tolist())
        row=dict(t=t,target=check(target),output=check(pred),codec=check(after),ids=ids.tolist(),label=truth.tolist())
        print(t,row['output']['gap'],row['output']['grip'],flush=True)
        rows.append(row)
    dest.write_text(json.dumps(rows,indent=2))
    print('complete',len(rows),flush=True)
if __name__=='__main__':
    import sys
    diagnose(*map(Path,sys.argv[1:5]))
