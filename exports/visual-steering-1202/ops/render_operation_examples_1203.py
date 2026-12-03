import json,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
d=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path[:0]=[str(b/'data'),str(b/'inference')]
from robotwin50_pipeline import episode_data,frame_geometry
from build_visual_pair import prepare_source,decode_image,HEAD
from visual_guidance import render_guidance
manifest=json.loads((d/'source_manifest.json').read_text())
out=b/'results/operation-examples-1203';out.mkdir(exist_ok=True)
rows=[]
for task in ('open_laptop','click_bell','place_a2b_right'):
    label=d/'annotations'/task/'episode_000000.json'
    if not label.exists():continue
    labels=json.loads(label.read_text());cfg=next(s for s in manifest['sources'] if s['name']==task)
    source=prepare_source(cfg);_,table,_,_,native,_=episode_data(cfg,source,0)
    selected=[(s['start_frame'],s) for s in labels['segments']]
    sheet=Image.new('RGB',(640,len(selected)*264),'white');draw=ImageDraw.Draw(sheet)
    examples=[]
    for row,(frame,segment) in enumerate(selected):
        raw=decode_image(table[HEAD][frame].as_py(),source['root'])
        guidance=frame_geometry(native,frame,segment,raw,labels['segments'])
        marked=render_guidance(raw,guidance)
        draw.text((4,row*264+3),f'{task} | frame {frame} | raw / marked',fill='black')
        sheet.paste(Image.fromarray(raw).resize((320,240)),(0,row*264+24))
        sheet.paste(Image.fromarray(marked).resize((320,240)),(320,row*264+24))
        examples.append(dict(frame=frame,instruction=segment['instruction'],guidance=guidance))
    sheet.save(out/f'{task}.png')
    rows.append(dict(task=task,examples=examples))
(out/'examples.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
# The shared disc renderer has identical pixels for grasp and operation roles.
rgb=np.full((240,320,3),220,np.uint8)
point=dict(schema='gr00t2-points-v1',event_points=[dict(arm='left',kind='contact',uv=[120,100])])
assert np.array_equal(render_guidance(rgb,point),render_guidance(rgb,dict(arm='left',grasp=[120,100])))
from hydra import compose,initialize_config_dir
with initialize_config_dir(version_base='1.1',config_dir=str(b/'training/config')):
    cfg=compose(config_name='sidney_visual');acceptance=compose(config_name='sidney_visual_acceptance')
    assert (cfg.actor.global_batch_size,cfg.actor.micro_batch_size,cfg.runner.max_steps)==(32,16,50000)
    assert acceptance.actor.global_batch_size==16
print(json.dumps(dict(tasks=[r['task'] for r in rows],output=str(out),contact_disc_same_pixels=True,
                      sft_global_batch=32,sft_microbatch=16,sft_updates=50000)))
