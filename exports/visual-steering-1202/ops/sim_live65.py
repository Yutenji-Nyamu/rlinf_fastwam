"""Use Dojo's formal FP32 policy on frozen inputs. Does not update or write weights."""
import json
from pathlib import Path
import sys

import numpy as np
from omegaconf import OmegaConf
import torch
from openpi.models.model import Observation
from rlinf.models.embodiment.openpi import get_model


@torch.inference_mode()
def main(formal,root,folder):
    model = get_model(OmegaConf.load(formal / "config/formal.yaml").actor.model).cuda().eval()
    model.requires_grad_(False)

    def predict(head, wrists, state, prompts, key):
        x = dict(main_images=torch.from_numpy(head), wrist_images=torch.from_numpy(wrists),
                 states=torch.from_numpy(state), task_descriptions=prompts, extra_view_images=None)
        obs = Observation.from_dict(model.precision_processor(model.input_transform(model.obs_processor(x), transpose=False)))
        z = np.random.default_rng([20261130, key, 0]).standard_normal((len(prompts),50,32),dtype=np.float32)
        if len(prompts)==8:z[4:]=z[:4]
        output = model.sample_actions(obs, noise=torch.from_numpy(z).cuda(), mode="eval", compute_values=False)
        act = model.output_transform({"actions": output["actions"], "state": obs.state})["actions"]
        return act.detach().float().cpu().numpy()


    from sim_spatial_render import SplitSpaceSensor,GBufferSplitSpaceSensor,DynamicMeshRegistry,Rotation,camera,pose,remap
    from spatialrt.adapters.robolab import _decimate_single_group
    import time
    from scipy.ndimage import gaussian_filter,maximum_filter
    raw=root.parent/'profile58/DE/spatial/worker/usd'
    plate=np.load(raw/'plate0.npz')['im0']
    baseline=np.load(raw/'state0.npz')
    f=float(baseline['lens0'][0,0])
    def matrix(v):
        out=np.tile(np.eye(4),(len(v),1,1))
        out[:,:3,:3]=Rotation.from_quat(v[:,[4,5,6,3]]).as_matrix()
        out[:,:3,3]=v[:,:3]
        return out
    def cuda(a):return torch.tensor(a,dtype=torch.float32,device='cuda:0')
    shots=[]
    from sim_ground64 import Table,cv2
    cv2.setNumThreads(1)
    from sim_bottle65 import versions
    rank=int(folder.parents[1].name)
    pick=json.loads((root/'choice.json').read_bytes())['choice'] if (root/'choice.json').exists() else 'shadow'
    print('variant',pick,'native control',rank==0,flush=True)
    tables=[]
    scenes=[]
    h,w=plate.shape[:2]
    indices=torch.zeros((1,),dtype=torch.int32,device='cuda:0')
    for tick in range(0,2000,50):
        name=folder/f"input{tick}.npz"
        start_wait=time.monotonic()
        while not name.exists():
            if (folder/'done').exists() or (folder/'failed').exists():return
            if time.monotonic()-start_wait>810:raise TimeoutError(name)
            time.sleep(.1)
        data=dict(np.load(name))
        actual=data['main']
        mixed=actual.copy()
        if tick==0:print('input shapes', actual.shape,plate.shape, data['wrists'].shape, flush=True)
        cams=matrix(data["view"])
        started=time.perf_counter()
        for i in (range(4,8) if rank else []):
            transforms=data['world'+str(i)]
            ph=data['physics'+str(i)]
            valid=np.isfinite(ph).all(-1)&(np.linalg.norm(ph[:,3:],axis=-1)>.8)
            if valid.any():transforms[valid]=matrix(ph[valid][:,[0,1,2,6,3,4,5]])
            if not tick:tables.append(Table(folder,i,actual[i],data['view'][i-4],ph,plate))
            view=cams[i-4]
            offset=view[:3,3]-baseline['pose0'][:3]
            transforms[:,:3,3]-=offset
            view[:3,3]-=offset
            poses=SplitSpaceSensor.convert_rh_links_to_cuda(cuda(pose(transforms)[None]))
            view=cuda(camera(view)[None])
            if tick==0:
                raw=folder/("layout"+str(i))
                links=json.loads((raw/'links.json').read_text())['links']
                geo=dict(np.load(raw/'meshes.npz'))
                registry=DynamicMeshRegistry()
                for j,name in enumerate(links):
                    v,t,c=[geo[f"{key}{j}"] for key in "vfc"]
                    v,t,c,_,_=_decimate_single_group(v,t,c,np.full(len(v),.4,dtype="f"),None,1800)
                    for key,mesh in zip("vfc",(v,t,c)):geo[f"{key}{j}"]=mesh
                    registry.add_link_mesh(v,t,name=name,vertex_colors_rgb=c)
                sensor=GBufferSplitSpaceSensor(registry,plate[None].copy(),np.full((1,h,w),1.e4,dtype="f"),1,
                        fov_deg=np.degrees(2*np.arctan(w/(2*f))),exposure_scale=1.)
                d0=sensor.render(poses,view,indices,True)[0,:,:,3].float().cpu().numpy().copy()
                colors=[]
                for j,name in enumerate(links):
                    col,_=remap(geo[f"v{j}"],transforms[j],cams[i-4],f,actual[i],d0,plate,geo[f"c{j}"])
                    colors.append(col)
                sensor.v_col[:,:3].copy_(torch.as_tensor(np.concatenate(colors)))
                sensor.v_col[:,3]=-1.
                old=sensor.render(poses,view,indices,False)[0].cpu().numpy().copy()
                scenes.append((sensor,actual[i].copy(),old,d0))
            else:
                sensor,start,old,d0=scenes[i-4]
                img=sensor.render(poses,view,indices,False)[0].cpu().numpy().copy()
                # Preserve all static pixels from frame zero, redraw newly occupied and vacated regions.
                moving=abs(img.astype('f')-old).max(-1)>5
                mask=gaussian_filter(maximum_filter(moving.astype('f'),size=7),1.35)
                mixed[i]=(start+(img.astype('f')-start)*mask[...,None]).clip(0,255).round().astype('uint8')
                m=tables[i-4]
                base=m.variants(mixed[i],ph)['shadow']
                mixed[i]=base if pick=='shadow' else versions(m,base,ph)[pick]
        synthesis_ms=(time.perf_counter()-started)*1000
        np.save(folder/f'candidate{tick}.npy',mixed[4:])
        actions=predict(mixed,data['wrists'],data['state'],data['labels'].tolist(),tick)
        anchor=predict(actual,data['wrists'],data['state'],data['labels'].tolist(),tick)
        # Give each matched pair an identical first command. Native RTX repeats
        # are not pixel-identical even before substituting the camera.
        if tick==0:
            print('native start actions max',float(np.max(abs(actions[4:]-actions[:4]))),flush=True)
            if rank in (0,1):
                prev=root.parent/'accel64/live64/0/case/worker'
                with np.load(prev/'input0.npz') as before:
                    assert data['labels'].tolist()==before['labels'].tolist()
                    print('reset state deviation',float(np.max(abs(data['state']-before['state']))),flush=True)
                actions[:4]=np.load(prev/'act0.npy')[:4]
            actions[4:]=actions[:4].copy()
            anchor[4:]=anchor[:4].copy()
        np.save(folder/f'anchor{tick}.npy',anchor)
        error=(actions-anchor)[4:,:,[0,1,2,3,4,5,7,8,9,10,11,12]]
        row=dict(step=tick,head_ms=synthesis_ms,rms=float(np.degrees(np.mean(error**2)**.5)),mae=float(np.mean(abs(mixed.astype('f')[4:]-actual[4:]))))
        print(row,flush=True)
        shots.append(row)
        (folder/'head-only.json').write_text(json.dumps(shots))
        tmp=folder/'send.npy'
        np.save(tmp,actions)
        tmp.replace(folder/f'act{tick}.npy')
if __name__=='__main__':
    folder=Path(sys.argv[3])
    try:main(Path(sys.argv[1]),Path(sys.argv[2]),folder)
    except Exception:
        (folder/'failed').touch()
        raise
