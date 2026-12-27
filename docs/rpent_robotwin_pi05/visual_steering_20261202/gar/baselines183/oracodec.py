"""RT2 to Ora adapter. The actual codec, normalization and tokenizer come from Ora."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

# x forward, y left, z up, expressed around the robot base line.
WORLD=np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
BASE=np.array([0.,-.45,-.025])
# PEAR home / first Ora interface. Kept to reproduce the initial orientation.
# PEAR Euler angles use this convention independently of the Ora YAM rig.
HAND=np.array([[0.,0.,-1.],[1.,0.,0.],[0.,-1.,0.]])
# In the Ora model's YAM station, the forward home pose has x right,
# y down and z forward. Align the RT2 base line y=-0.4195 with x=0.2525
# and the known RT2 table height 0.715 with the YAM tabletop at 0.75.
YAM_HAND=np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
YAM_BASE=np.array([0.,-.672,-.035])
def read(f):return json.loads(Path(f).read_bytes())
def mat(q):
    q=np.asarray(q)
    return Rotation.from_quat(np.roll(q.reshape(-1,4),-1,axis=1)).as_matrix().reshape(q.shape[:-1]+(3,3))
def rot6(r):return np.concatenate((r[...,0],r[...,1]),axis=-1)
def unrot(r):
    def unit(v):return v/np.linalg.norm(v,axis=-1,keepdims=True)
    a=unit(r[...,:3]);c=unit(np.cross(a,r[...,3:]))
    return np.stack((a,np.cross(c,a),c),-1)
def format20(x,r,g):
    return np.concatenate((x,rot6(r),g[...,None]),axis=-1).reshape(x.shape[:-2]+(20,)).astype('f')
def absolute(tcp,rig='yam'):
    if rig not in ('yam','early'):raise ValueError(rig)
    base,hand=(YAM_BASE,YAM_HAND) if rig=='yam' else (BASE,HAND)
    return format20((tcp[...,:3]-base)@WORLD.T,WORLD@mat(tcp[...,3:7])@hand,1.-tcp[...,7])
def relative(anchor,target):
    r=WORLD@mat(target[...,3:7])@np.swapaxes(mat(anchor[...,3:7]),-2,-1)@WORLD.T
    return format20((target[...,:3]-anchor[...,:3])@WORLD.T,r,1.-target[...,7])
def recover(anchor,rows):
    y=rows.reshape(rows.shape[:-1]+(2,10)).astype('d')
    x=anchor[...,:3]+y[...,:3]@WORLD
    r=WORLD.T@unrot(y[...,3:9])@WORLD@mat(anchor[...,3:7])
    q=Rotation.from_matrix(r.reshape(-1,3,3)).as_quat().reshape(y.shape[:-1]+(4,))
    return np.concatenate((x,np.roll(q,1,axis=-1),1.-np.clip(y[...,9:10],0,1)),axis=-1)

class OraCodec:
    def __init__(self,root):
        from ora.models.tokenizers.fsq_action import FSQActionTokenizerCfg,FSQActionTokenizer
        from ora.models.base_adapter import FMVLAAdapter
        root=Path(root)
        self.cfg=read(root/'action_config.json')
        self.adapter=FMVLAAdapter
        tok=self.cfg['action_tokenizer'].copy()
        tok.pop('class_path',None)
        for k in ['checkpoint_path','statistics_path']:tok[k]=str(root/tok[k])
        self.codec=FSQActionTokenizer(FSQActionTokenizerCfg(**tok))
        self.stats=next(iter(read(root/'norm_stats.json').values()))
        self.codec.validate_norm_stats(self.stats['action'],self.cfg['action_norm_type'])
        assert self.cfg['action_horizon']==self.cfg['trained_replan_stride']==5
        self.base=self.cfg['token_layout']['action_token_offset']
    def norm(self,x,kind='action'):
        return self.adapter._normalize(x,self.cfg[kind+'_norm_type'],self.stats[kind])
    def encode(self,windows):
        x=self.norm(windows)
        return np.array(self.codec.encode_batch(x),dtype='i')
    def decode(self,ids):
        import torch
        assert ids.shape[-1]==5 and ids.min()>=0 and ids.max()<4096
        with torch.inference_mode():
            x=self.codec.codec.decode_policy_tokens(torch.as_tensor(ids,dtype=torch.long)).numpy()
        return self.adapter._denormalize(x,self.cfg['action_norm_type'],self.stats['action'])

def check(root,ref,out):
    codec=OraCodec(root)
    results=[]
    out.mkdir(exist_ok=True)
    for f in sorted(ref.glob('*-reference.npz')):
        prior=read(f.with_suffix('.json'))
        if not(prior['success'] and prior['stable']):continue
        y=np.load(f)
        steps=y['tcp']
        # Anchors are measured. The robot uses the absolute commanded finger fractions.
        q=y['q']
        target=steps.copy()
        target[1:,:,7]=q[:,[6,13]]
        for stride in [1.,50/30]:
            clock=np.rint(np.arange(0,len(q),stride)).astype(int)
            idx=clock[:(len(clock)//5)*5].reshape(-1,5)
            base=steps[np.maximum(idx[:,0]-round(5*stride),0)][:,None]
            goal=target[idx]
            rows=relative(base,goal)
            raw=recover(base,rows)
            assert np.max(abs(raw[...,:3]-goal[...,:3]))<1e-6
            assert np.max(abs(mat(raw[...,3:7])-mat(goal[...,3:7])))<1e-5
            ids=codec.encode(rows)
            outrows=codec.decode(ids)
            recon=recover(base,outrows)
            mm=np.linalg.norm(recon[...,:3]-goal[...,:3],axis=-1)*1000
            r=mat(recon[...,3:7])@np.swapaxes(mat(goal[...,3:7]),-2,-1)
            deg=np.rad2deg(Rotation.from_matrix(r.reshape(-1,3,3)).magnitude())
            z=recon[...,7]-goal[...,7]
            def summary(x):return [round(float(u),3) for u in np.quantile(x,[.5,.95,1.])]
            row=dict(seed=prior['seed'],hz=round(50/stride),windows=len(ids),translation_mm=summary(mm),
                     rotation_degrees=summary(deg),gripper_abs=summary(abs(z)),gripper_crossings=int(((recon[...,7]>.5)!=(goal[...,7]>.5)).sum()))
            print(row);results.append(row)
            np.savez(out/(str(prior['seed'])+'-'+str(row['hz'])+'.npz'),ids=ids,rows=rows,decoded=outrows,
                     target=goal,recovered=recon,clock=idx,anchor=base)
    (out/'errors.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    import sys
    check(*map(Path,sys.argv[1:4]))
