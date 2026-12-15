"""Compare replay inputs before the first command, then inspect object movement after 50 commands."""
from pathlib import Path
import json
import numpy as np


def take(root):
    e=root.parent/'accel60'
    a=root.parent/'accel64'
    p=root.parent/'accel65'
    packs=[]
    for kind,paths in [('DE',[e/'DE/ref',e/'DE/repeat',a/'DE32',p/'DE48',p/'DE56',p/'reset65',root/'DE56']),
                       ('DG',[e/'DG/ref',e/'DG/repeat',a/'DG64short',p/'DG96short',root/'DG96'])]:
        for folder in paths:
            for obs in sorted(folder.glob('*/case/worker/observations.npz')):
                i=int(obs.parents[2].name)
                rank=i%(2 if kind=='DE' else 4)
                ref=e/kind/'repeat'/str(rank)/'case/worker/observations.npz'
                if not obs.parent.joinpath('measurement.json').is_file():continue
                with np.load(ref) as x, np.load(obs) as y:
                    row=dict(group=i,run=folder.parent.name+'/'+folder.name,kind=kind,rank=rank)
                    row['inputs_equal']=bool(np.array_equal(x['actions'],y['actions']))
                    row['changed']=[k for k in x.files if not np.array_equal(x[k],y[k])]
                    for t in ('0','50'):
                        pose=t+'_poses'
                        delta=(y[pose][:,:,:3]-x[pose][:,:,:3])*1000.
                        dot=(x[pose][:,:,3:]*y[pose][:,:,3:]).sum(-1)
                        turn=np.minimum(np.linalg.norm(x[pose][:,:,3:]-y[pose][:,:,3:],axis=-1),
                                        np.linalg.norm(x[pose][:,:,3:]+y[pose][:,:,3:],axis=-1))
                        row[t]=dict(max_mm=float(abs(delta).max()),max_deg=float(np.degrees(4*np.arcsin(np.clip(turn/2,0,1))).max()),
                                    state_max=float(abs(x[t+'_states']-y[t+'_states']).max()),
                                    camera_mae=[float(abs(x[t+'_'+key].astype('f')-y[t+'_'+key]).mean())for key in ('main_images','wrist_images')])
                        if abs(delta).max()>0:
                            row[t].update(count=int((abs(delta).max(-1)>0).sum()),axes_mm=abs(delta).max((0,1)).tolist(),
                                          scene6=np.round(delta[6],6).tolist())
                    if kind=='DE' and rank==0:
                        row['layout6']=dict(start=x['0_poses'][6,3,:3].tolist(),native_end=x['50_poses'][6,3,:3].tolist(),
                                           end=y['50_poses'][6,3,:3].tolist())
                    packs.append(row)
    (root/'phys.json').write_text(json.dumps(packs))
    print(len(packs),'groups',sum(x['inputs_equal']for x in packs),'same tapes')
    for x in packs:
        if x['0']['max_mm'] or x['50']['max_mm']:
            print(x['run'],x['group'],round(x['0']['max_mm'],5),round(x['50']['max_mm'],4),x['changed'])

if __name__=='__main__':
    import sys
    take(Path(sys.argv[1]))
