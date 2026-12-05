"""Read the two pending lift_pot trajectories; no simulator or label mutation."""
import json
import sys
from pathlib import Path

import numpy as np

B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path[:0]=[str(B/'data'),str(B/'inference')]
from robotwin50_pipeline import episode_data
from build_visual_pair import prepare_source


def main():
    manifest=json.loads((D/'source_manifest.json').read_text())
    cfg=next(c for c in manifest['sources'] if c['name']=='lift_pot')
    source=prepare_source(cfg);rows=[]
    for ep in (0,3):
        label=json.loads((D/'annotations/lift_pot'/f'episode_{ep:06d}.json').read_text())
        _,_,_,_,native,prompts=episode_data(cfg,source,ep)
        boundaries=sorted({f for s in label['segments'] for f in (s['start_frame'],s['end_frame'])})
        frames=sorted({max(0,min(len(prompts)-1,f+d)) for f in boundaries for d in (-1,0,1)})
        arms={}
        for arm in ('left','right'):
            grip=native['arms'][arm]['gripper'];indices=native['indices']
            arms[arm]=dict(gripper_min=float(np.min(grip)),gripper_max=float(np.max(grip)),
                threshold_events=[e for e in native['events'] if e['arm']==arm],
                boundary_samples=[dict(frame=f,native_frame=int(indices[f]),
                    gripper=float(grip[int(indices[f])]),
                    tcp=native['arms'][arm]['tcp'][int(indices[f]),:3].tolist()) for f in frames])
        rows.append(dict(episode=ep,frames=len(prompts),native_path=native['path'],
            state_alignment_max_error=native['state_alignment_max_error'],arms=arms,
            stages=[dict(start=s['start_frame'],end=s['end_frame'],phase=s['semantic_phase'],
                verified_events=s.get('verified_events',[]),operation_points=s.get('operation_points',[]))
                for s in label['segments']]))
    report=dict(task='lift_pot',frame_alignment=cfg.get('frame_alignment'),
        gripper_closed_threshold=cfg['gripper_closed_threshold'],episodes=rows)
    out=B/'results/lift-pot-contact-evidence-1205.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(dict(output=str(out),**report),ensure_ascii=False))


if __name__=='__main__':main()
