"""Exercise the ordinary annotation and rendered-target review on a held-out natural success."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys

BASE=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
DATA=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
PY='/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python'
SDK='/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin'


def render_output(output):
    import pyarrow.parquet as pq
    from PIL import Image,ImageDraw
    sys.path.insert(0,str(BASE/'data'))
    from build_visual_pair import HEAD,decode_image
    from review_versions import review_is_current
    cfg=json.loads((output/'source_manifest.json').read_text())['sources'][0]
    name=cfg['name']
    label=json.loads((output/'annotations'/name/'episode_000000.json').read_text())
    receipt=json.loads((output/'target-review-1205'/name/'episode_000000.json').read_text())
    assert review_is_current(receipt,label,cfg)
    root=output/'joint'
    sub=Path('data/chunk-000/episode_000000.parquet')
    raw=pq.read_table(Path(cfg['canonical_root'])/sub)
    joint=pq.read_table(root/sub)
    for key in ('observation.state','action','observation.images.cam_left_wrist','observation.images.cam_right_wrist'):
        assert raw.column(key).equals(joint.column(key))
    labels=[json.loads(line) for line in (root/'labels/episode_000000.jsonl').read_text().splitlines()]
    assert len(labels)==joint.num_rows
    frames=list(dict.fromkeys([s['start_frame'] for s in label['segments']]+[joint.num_rows-1]))
    canvas=Image.new('RGB',(len(frames)*260,422),'white')
    draw=ImageDraw.Draw(canvas)
    for col,frame in enumerate(frames):
        x=col*260
        draw.text((x+4,3),f'Frame {frame} | raw',fill='black')
        draw.text((x+4,212),f'Frame {frame} | policy input',fill='black')
        for y,table,directory in [(18,raw,Path(cfg['canonical_root'])),(228,joint,root)]:
            image=decode_image(table[HEAD][frame].as_py(),directory)
            tile=Image.fromarray(image)
            tile.thumbnail((256,192),Image.Resampling.LANCZOS)
            canvas.paste(tile,(x,y))
    canvas.save(output/'plate-frames.jpg',quality=91)
    item=json.loads((output/'one-episode.json').read_text())['episodes'][0]
    request=json.loads((output/'requests'/name/'episode_000000.json').read_text())
    report=dict(task=name,seed=item['seed'],frames=joint.num_rows,review=receipt['status'],
                state_action_wrists_equal=True,commands=len(request['execution_context']['recorded_policy_commands']),
                phases=[{k:s[k] for k in ('start_frame','end_frame','instruction','arms')} for s in label['segments']],
                examples=[dict(frame=f,guidance=labels[f]['guidance']) for f in frames])
    (output/'plate-summary.json').write_text(json.dumps(report,indent=2))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int)
    parser.add_argument('--render-only',action='store_true')
    args=parser.parse_args()
    output=DATA/('natural-plate-check-1206' if args.seed is None else f'natural-plate-check-1206-{args.seed}')
    output.mkdir(exist_ok=True)
    if args.render_only:
        render_output(output)
        return
    subset=output/'one-episode.json'
    if not subset.exists():
        rows=[json.loads(p.read_text()) for p in sorted((DATA/'natural-rollouts/place_container_plate').glob('seed-*/done.json'))]
        successes=[r for r in rows if r['status']=='natural_success']
        selected=(random.Random(1206).choice(successes) if args.seed is None
                  else next(r for r in successes if r['seed']==args.seed))
        subset.write_text(json.dumps(dict(complete=True,episodes=[selected])))
    env={**os.environ,**json.loads((BASE/'inference-environment.json').read_text()),
         'CUDA_VISIBLE_DEVICES':'','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    env.pop('CODEX_SERVICE_TIER',None)
    def invoke(args):
        subprocess.run(args,cwd=BASE/'rpent',env=env,check=True)
    if not (output/'source_manifest.json').exists():
        invoke([PY,'-Bu',str(BASE/'data/prepare_collected_successes.py'),'--collection',str(subset),
                '--expert-manifest',str(DATA/'source_manifest.json'),'--output',str(output)])
    invoke([SDK+'/bin/python','-Bu',str(BASE/'data/robotwin50_annotate.py'),'--root',str(output),
            '--source-cache',str(BASE/'robotwin-source-cache'),'--tasks','place_container_plate','--workers','1'])
    entry="import sys,runpy;sys.path.append("+repr(SDK+'/lib/python3.11/site-packages')+");runpy.run_path("+repr(str(BASE/'data/review_destination_points.py'))+",run_name='__main__')"
    invoke([PY,'-Bu','-c',entry,'--root',str(output),'--workers','1','--tasks','place_container_plate'])
    invoke([PY,'-Bu',str(BASE/'data/robotwin50_pipeline.py'),'build','--manifest',str(output/'source_manifest.json'),
            '--annotations',str(output/'annotations'),'--tasks','place_container_plate','--limit-per-task','1',
            '--output',str(output/'joint'),'--resume'])
    render_output(output)


if __name__=='__main__':
    main()
