"""Write a compact, public, image-grounded receipt from the actual rebuilt training rows."""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw
import pyarrow.parquet as pq
from random_collected_review import BASE, OUT, read

sys.path.insert(0,str(BASE/'data'))
from build_visual_pair import HEAD, decode_image

def main():
    reviewed_samples = read(BASE/'results/random-collected-1206/review.json')
    roots = [OUT/row['name'] for row in reviewed_samples if row['status'] in ('natural_success','recovered')]
    rows=[]; visuals=[]; geometry=[]
    for p in sorted(roots):
        f=read(p/'finished.json');task=f['task']
        if task not in ('scan_object','beat_block_hammer','click_alarmclock','click_bell'):continue
        review=read(p/'target-review-1205'/task/'episode_000000.json')
        if 'recorded_contact' not in review:raise ValueError(f"Pending revision {f['name']}")
        joint=p/f.get('joint_directory','joint')
        lines=[json.loads(line) for line in (joint/'labels/episode_000000.jsonl').read_text().splitlines()]
        evidence=review['recorded_contact']; n=len(lines)
        row=dict(task=task,seed=f['seed'],outcome=f['status'],frames=n,evidence=evidence)
        if task=='click_alarmclock':
            source=Path(read(p/'selected.json')['episodes'][0]['policy_run'])
            geo=read(source.parent/'static-contact-measurement.json')
            row['calibration']={k:geo[k] for k in ('point_id','image_wh','uv','head_mae','contact_crop_mae','renderer_pci')}
        rows.append(row)
        if task=='scan_object':
            present=evidence['present_start'];scan=evidence['scan_start']
            phases=(present-1,present,scan,n-1);caption='scan'
            trace=evidence.get('phases') or [dict(kind='present',start=present,end=scan-1),dict(kind='scan',start=scan,end=n-1)]
            if evidence.get('mode')=='recorded_replans':
                assert [p['start'] for p in trace[1:]]==[p['end']+1 for p in trace[:-1]]
                assert all(p['face_max_error_px']<=evidence['cross_half_length_px'] for p in trace if p['kind']=='scan')
                phases=(present-1,scan,next(p['start'] for p in trace if p['start']>=200 and p['kind']=='scan'),n-1)
            for step in trace:
              for frame in range(step['start'],step['end']+1):
                pts=lines[frame]['guidance']['event_points']
                assert len(pts)==1 and pts[0]['kind']=='target'
                assert pts[0]['arm']==evidence['box_arm' if step['kind']=='present' else 'scanner_arm']
        elif f['seed']==100007:
            phases=(132,133,142,143);caption='hammer'
            assert not lines[142]['guidance']['event_points'] and lines[143]['guidance']['event_points'][0]['kind']=='source'
        elif f['seed'] in (100048,100029):
            phases=(0,n//3,n//2,n-1);caption='clock'
            if f['seed']==100029:
                assert 'Approach' in lines[0]['instruction'] and lines[0]['guidance']['event_points']
        else:continue
        marked=pq.read_table(joint/'data/chunk-000/episode_000000.parquet',columns=[HEAD])
        imgs=[]
        for i in phases:
            img=Image.fromarray(decode_image(marked[HEAD][i].as_py(),joint))
            img.thumbnail((245,184),Image.Resampling.LANCZOS)
            imgs.append((img,i))
        visuals.append((caption,f['seed'],imgs))
    dst=BASE/'results'
    classes={name:sum(read(p/'finished.json')['status']==name for p in roots) for name in ('natural_success','recovered')}
    result=dict(sample_counts=classes,sampled_positive_actions=sum(read(p/'finished.json')['frames'] for p in roots),
                rows=rows)
    (dst/'recorded-contact-audit-1206.json').write_text(json.dumps(result,indent=2))
    sheet=Image.new('RGB',(4*245,len(visuals)*207),'#17212b');draw=ImageDraw.Draw(sheet)
    for j,(caption,seed,imgs) in enumerate(visuals):
        for k,(im,i) in enumerate(imgs):
            x=k*245;y=j*207;sheet.paste(im,(x,y));draw.text((x+4,y+184),f'{caption} {seed} / frame {i}',fill='white')
    sheet.save(dst/'recorded-contact-audit-1206.jpg',quality=89)
    print(json.dumps({k:result[k] for k in ('sample_counts','sampled_positive_actions')}))

if __name__=='__main__':main()
