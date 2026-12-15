"""Localize policy sensitivity using paired, saved Dojo observations. No physics or training."""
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

    def predict(head, wrists, state, prompts, key, paired=True):
        x = dict(main_images=torch.from_numpy(head), wrist_images=torch.from_numpy(wrists),
                 states=torch.from_numpy(state), task_descriptions=prompts, extra_view_images=None)
        obs = Observation.from_dict(model.precision_processor(model.input_transform(model.obs_processor(x), transpose=False)))
        z = np.random.default_rng([20261130, key, 0]).standard_normal((len(prompts),50,32),dtype=np.float32)
        if len(prompts)==8 and paired:z[4:]=z[:4]
        output = model.sample_actions(obs, noise=torch.from_numpy(z).cuda(), mode="eval", compute_values=False)
        act = model.output_transform({"actions": output["actions"], "state": obs.state})["actions"]
        return act.detach().float().cpu().numpy()


    # The original replay takes an independent noise block for each
    # layout. Match the 8-way grouping of the warmup replay tapes.
    reset=[]
    for key in ('DE','DG'):
        cases=[('repeat',root/'reset65'/str(j),j%2)for j in range(4)] if key=='DE' else [
            ('short',root/'DG96short'/str(j),j%4)for j in range(6)]
        if key=='DE':
            cases += [('width56',root/'DE56'/str(j),j%2) for j in range(7)]
            cases += [('width48',root/'DE48'/str(j),j%2) for j in range(6)]
        else:cases += [('short64',root.parent/'accel64/DG64short'/str(j),j) for j in range(4)]
        for tag,case,j in cases:
            folder1=case/'case/worker'
            if not (folder1/'measurement.json').exists():continue
            ref=root.parent/f'accel60/{key}/repeat/{j}/case/worker'
            info=json.loads((ref/'measurement.json').read_text())
            other=json.loads((folder1/'measurement.json').read_text())
            assert other['ids']==info['ids'] and other['prompts']==info['prompts']
            with np.load(ref/'observations.npz') as a,np.load(folder1/'observations.npz') as b:
                for lo in range(0,len(info['ids']),8):
                    part=slice(lo,lo+8)
                    seed=info['ids'][lo]
                    def run(d):
                        return predict(d['0_main_images'][part],d['0_wrist_images'][part],a['0_states'][part],info['prompts'][part],seed,False)
                    delta=run(b)-run(a)
                    arm=np.degrees(np.mean(delta[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]]**2,axis=(1,2))**.5)
                    reset.append(dict(tag=tag,change=other['change'],group=int(case.name),rank=j,ids=info['ids'][part],arm=arm.tolist()))
    (root/'reset-actions.json').write_text(json.dumps(reset))
    rows=[]
    for tick in range(50,700,50):
        data=dict(np.load(folder/f'input{tick}.npz'))
        head=data['main'].copy()
        head[4:]=np.stack([np.load(root/f'hull{j}-{tick}.npy')for j in range(4,8)])
        act=predict(head,data['wrists'],data['state'],data['labels'].tolist(),tick)
        anchor=np.load(folder/f'anchor{tick}.npy')
        angles=[0,1,2,3,4,5,7,8,9,10,11,12]
        def deg(diff):
            return np.degrees(np.sqrt(np.mean(diff[4:][:,:,angles]**2,axis=(1,2)))).tolist()
        from sim_bottle65 import versions
        if tick==50:
            from sim_ground64 import Table,cv2
            cv2.setNumThreads(1)
            plate=np.load(root.parent/'profile58/DE/spatial/worker/usd/plate0.npz')['im0']
            x=dict(np.load(folder/'input0.npz'))
            tables=[Table(folder,i,x['main'][i],x['view'][i-4],x[f'physics{i}'],plate)for i in range(4,8)]
        rgb=np.load(root.parent/'accel64/table'/f'views{tick}.npz')['shadow']
        head[4:]=np.stack([versions(m,rgb[j],data[f'physics{j+4}'])['both']for j,m in enumerate(tables)])
        original=predict(head,data['wrists'],data['state'],data['labels'].tolist(),tick)
        extras={}
        if (root/'still.json').is_file():
            for var in ['still','covered','combined']:
                head[4:]=np.stack([np.load(root/f'still-{j}-{tick}.npz')[var]for j in range(4,8)])
                alt=predict(head,data['wrists'],data['state'],data['labels'].tolist(),tick)
                extras[var]=deg(alt-anchor)
        # In three unobstructed views test one bottle. Hold the other seven
        # inputs, noise, object state and both wrist images fixed.
        if (root/f'diffuse-uv-{tick}.npy').exists():
            head[4:]=np.stack([np.load(root/f'hull{j}-{tick}.npy')for j in range(4,8)])
            for mode in ['raw','filtered','diffuse']:
                head[7]=np.load(root/f'{mode}-uv-{tick}.npy')
                probe=predict(head,data['wrists'],data['state'],data['labels'].tolist(),tick)
                extras['uv_'+mode]=deg(probe-anchor)
                extras['control_'+mode]=float(np.max(abs(probe[:7]-act[:7])))
            # Test joint edits under the same image and noise. The two
            # native crop restorations below only localize remaining error.
            diffuse=head[7].copy()
            base=np.load(root/f'hull7-{tick}.npy')
            blend=np.load(root/f'still-7-{tick}.npz')['combined'].copy()
            changed=np.any(diffuse!=base,axis=-1)
            blend[changed]=diffuse[changed]
            for name in ['together','native_bottle','native_left','native_right']:
                trial=blend.copy()
                if name=='native_bottle':
                    from scipy.ndimage import binary_dilation
                    region=binary_dilation(changed,iterations=5)
                    trial[region]=data['main'][7][region]
                if name=='native_left':trial[:,:320]=data['main'][7,:,:320]
                if name=='native_right':trial[:,320:]=data['main'][7,:,320:]
                head[7]=trial
                probe=predict(head,data['wrists'],data['state'],data['labels'].tolist(),tick)
                extras[name]=deg(probe-anchor)
        rows.append(dict(step=tick,vs_native=deg(act-anchor),vs_full=deg(act-original),full=deg(original-anchor),**extras))
    (root/'hull-actions.json').write_text(json.dumps(rows))
    print('hull',float(np.mean([r['vs_full'] for r in rows])),flush=True)
if __name__=='__main__':
    root=Path(sys.argv[2])
    main(Path(sys.argv[1]),root,root.parent/'accel61/policy3/0/case/worker')
