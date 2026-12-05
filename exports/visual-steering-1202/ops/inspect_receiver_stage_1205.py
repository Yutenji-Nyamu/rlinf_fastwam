"""Read the three pan trajectories and archived arm assignment; CPU, no label mutation."""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path[:0]=[str(B/'data'),str(B/'inference')]
from build_visual_pair import prepare_source
from robotwin50_pipeline import episode_data


def runs(mask):
    starts=np.flatnonzero(mask & ~np.r_[False,mask[:-1]])
    ends=np.flatnonzero(mask & ~np.r_[mask[1:],False])
    return [[int(a),int(b)] for a,b in zip(starts,ends)]


def main():
    manifest=json.loads((D/'source_manifest.json').read_text())
    cfg=next(c for c in manifest['sources'] if c['name']=='place_bread_skillet')
    source=prepare_source(cfg)
    with zipfile.ZipFile(cfg['native_archive']) as archive:
        prefix=cfg['native_file_template'].split('/data/')[0]
        scenes=json.loads(archive.read(prefix+'/scene_info.json'))
    rows=[]
    for ep in (0,30,33):
        labels=json.loads((D/'annotations/place_bread_skillet'/f'episode_{ep:06d}.json').read_text())
        _,_,state,action,native,_=episode_data(cfg,source,ep)
        scene=scenes.get(f'episode_{ep}',scenes.get(f'episode{ep}'))
        traces={}
        for arm,offset in [('left',0),('right',7)]:
            tcp=native['arms'][arm]['tcp'][native['indices']]
            qstep=np.r_[0,np.max(np.abs(np.diff(state[:,offset:offset+6],axis=0)),axis=1)]
            astep=np.r_[0,np.max(np.abs(np.diff(action[:,offset:offset+6],axis=0)),axis=1)]
            dxyz=np.r_[0,np.linalg.norm(np.diff(tcp[:,:3],axis=0),axis=1)]
            traces[arm]=dict(state_step_max=qstep.tolist(),action_step_max=astep.tolist(),
                tcp_step_m=dxyz.tolist(),state_active_runs_1e3=runs(qstep>1e-3),
                action_active_runs_1e3=runs(astep>1e-3),tcp_active_runs_5e4=runs(dxyz>5e-4))
        rows.append(dict(episode=ep,frames=len(state),scene=scene,events=native['events'],
            native_indices=native['indices'].tolist(),traces=traces,
            segments=[dict(start=s['start_frame'],end=s['end_frame'],instruction=s['instruction'])
                      for s in labels['segments']]))
    out=B/'results/receiver-stage-evidence-1205.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    print(json.dumps(dict(output=str(out),episodes=[dict(episode=r['episode'],frames=r['frames'],
        scene=r['scene'],segments=r['segments'],events=r['events'],
        motion={arm:{key:value for key,value in t.items() if 'runs' in key} for arm,t in r['traces'].items()})
        for r in rows]),ensure_ascii=False))


if __name__=='__main__':main()
