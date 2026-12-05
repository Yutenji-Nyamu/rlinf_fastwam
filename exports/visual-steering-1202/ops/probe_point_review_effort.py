"""Compare low-effort point review on the same pre-review labels and recorded images."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import sys

BASE=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
DATA=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
OUT=DATA/'regular-budget-probe-1206/point-review'


def read(path):
    return json.loads(path.read_text())


def one(pair):
    from review_destination_points import review
    from robotwin50_pipeline import episode_data, frame_geometry
    from build_visual_pair import HEAD,decode_image,prepare_source
    from review_frames import semantic_review_frames
    source_name,task=pair
    source=DATA/source_name
    dest=OUT/task
    cfg=next(s for s in read(source/'source_manifest.json')['sources'] if s['name']==task)
    rel=Path(task)/'episode_000000.json'
    path=dest/'annotations'/rel
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        before=source/'revision-history/task-goal-v4'/task/'episode_000000.before.json'
        shutil.copyfile(before,path)
        request=dest/'requests'/rel
        request.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/'requests'/rel,request)
    receipt=review(cfg,0,dest)
    baseline=read(source/'annotations'/rel)
    candidate=read(path)
    source_info=prepare_source(cfg)
    _,table,_,_,native,prompts=episode_data(cfg,source_info,0)
    frames=sorted(set(semantic_review_frames(baseline['segments'],len(prompts),native['indices']))|
                  set(semantic_review_frames(candidate['segments'],len(prompts),native['indices'])))
    rows=[]
    for f in frames:
        raw=decode_image(table[HEAD][f].as_py(),source_info['root'])
        def marks(label):
            stage=next(s for s in label['segments'] if s['start_frame']<=f<=s['end_frame'])
            points=frame_geometry(native,f,stage,raw,label['segments'])['event_points']
            return {(p['arm'],p['kind']):p['uv'] for p in points}
        ref,actual=marks(baseline),marks(candidate)
        shared=ref.keys()&actual.keys()
        delta={'.'.join(k):round(math.dist(ref[k],actual[k]),2) for k in sorted(shared)}
        rows.append(dict(frame=f,missing=sorted(ref.keys()-actual.keys()),extra=sorted(actual.keys()-ref.keys()),
                         pixels=delta))
    return dict(task=task,model=receipt['model'],status=receipt['status'],frames=rows,
                raw_width=int(raw.shape[1]),raw_height=int(raw.shape[0]))


def main():
    os.environ.update(json.loads((BASE/'inference-environment.json').read_text()))
    os.environ['CUDA_VISIBLE_DEVICES']=''
    os.environ.pop('CODEX_SERVICE_TIER',None)
    os.chdir(BASE/'rpent')
    sys.path[:0]=[str(BASE/'data'),str(BASE/'inference'),str(BASE/'rpent')]
    sys.path.append('/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/lib/python3.11/site-packages')
    import model_budget, review_destination_points
    from unittest.mock import patch
    cases=[('natural-plate-check-1206','place_container_plate'),('natural-success-examples-1205','handover_block')]
    def run(pair):
        try:return one(pair)
        except Exception as e:return dict(task=pair[1],status='error',error=repr(e))
    with patch.object(review_destination_points,'probe_config',lambda role,**kw: model_budget.probe_config(role,**{**kw,'effort':'low'})):
        with ThreadPoolExecutor(max_workers=2) as pool:
            rows=list(pool.map(run,cases))
    (OUT/'summary.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
