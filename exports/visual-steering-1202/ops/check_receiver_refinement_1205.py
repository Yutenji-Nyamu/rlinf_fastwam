"""Dry-run the motion-based stage split over the 50 official pan episodes; no model or writes to labels."""
import collections
import json
import sys
import zipfile
from pathlib import Path

B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path[:0]=[str(B/'data'),str(B/'inference')]
from build_visual_pair import prepare_source
from robotwin50_pipeline import episode_data
from refine_receiver_stage import refine_skillet_receiver_stage


def main():
    manifest=json.loads((D/'source_manifest.json').read_text())
    config=next(c for c in manifest['sources'] if c['name']=='place_bread_skillet')
    source=prepare_source(config)
    with zipfile.ZipFile(config['native_archive']) as archive:
        prefix=config['native_file_template'].split('/data/')[0]
        scenes=json.loads(archive.read(prefix+'/scene_info.json'))
    rows=[]
    for ep in range(50):
        labels=json.loads((D/'annotations/place_bread_skillet'/f'episode_{ep:06d}.json').read_text())
        _,_,_,action,native,_=episode_data(config,source,ep)
        scene=scenes.get(f'episode_{ep}',scenes.get(f'episode{ep}'))
        revised,report=refine_skillet_receiver_stage(labels,action,native['indices'],scene)
        rows.append(dict(episode=ep,**report,
            intervals=[[s['start_frame'],s['end_frame']] for s in revised['segments']]))
    result=dict(task='place_bread_skillet',episodes=len(rows),
                statuses=dict(collections.Counter(r['status'] for r in rows)),rows=rows)
    output=B/'results/receiver-refinement-check-1205.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(dict(output=str(output),**result),ensure_ascii=False))


if __name__=='__main__':main()
