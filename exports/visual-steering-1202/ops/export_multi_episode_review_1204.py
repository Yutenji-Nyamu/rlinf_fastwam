"""Export three diverse real episodes per task, reusing the exact training renderer."""
import ast, collections, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
D=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
sys.path[:0]=[str(B/'data'),str(B/'inference')]
from robotwin50_pipeline import episode_data,frame_geometry
from robotwin50_language import validate_labels,training_text
from build_visual_pair import prepare_source,decode_image,HEAD
from visual_guidance import render_guidance

def signature(a):
    # Arm/event order reflects execution variants; semantic phase names alone
    # are not comparable across independent annotation turns.
    events=tuple((e['arm'],e['kind']) for s in a['segments'] for e in s.get('verified_events',[]))
    arms=tuple(sorted({arm for s in a['segments'] for arm in s['arms']}))
    return arms,events

def select(labels,task):
    first=labels[0];remaining=labels[1:]
    second=max(remaining,key=lambda a:(signature(a)!=signature(first),
        len(set(signature(a)[0])-set(signature(first)[0])),
        abs(len(signature(a)[1])-len(signature(first)[1])),
        abs(a['segments'][-1]['end_frame']-first['segments'][-1]['end_frame'])))
    remaining=[a for a in remaining if a['episode_index']!=second['episode_index']]
    third=random.Random('review-1204:'+task).choice(remaining)
    return [(first,'首条'),(second,'动作臂／抓放顺序差异'),(third,'固定随机抽样')]

def main():
    out=B/'results/multi-episode-review-1204';(out/'images').mkdir(parents=True,exist_ok=True)
    old=ast.parse((B/'ops/export_label_gallery_1204.py').read_text())
    zh=next(ast.literal_eval(n.value) for n in old.body if isinstance(n,ast.Assign) and any(isinstance(v,ast.Name) and v.id=='ZH' for v in n.targets))
    manifest=json.loads((D/'source_manifest.json').read_text());tasks=[];overview=[]
    for config in sorted(manifest['sources'],key=lambda c:c['name']):
        task=config['name'];labels=[json.loads(p.read_text()) for p in sorted((D/'annotations'/task).glob('episode_*.json'))]
        assert len(labels)==50 and not any(a.get('visual_semantics_pending') for a in labels)
        source=prepare_source(config);episodes=[];rowtiles=[]
        for a,reason in select(labels,task):
            ep=a['episode_index'];_,table,state,action,native,prompts=episode_data(config,source,ep)
            segments=validate_labels(a,task,ep,len(prompts))
            selected=sorted({0,len(prompts)-1,*[(s['start_frame']+s['end_frame'])//2 for s in segments]})
            if len(selected)>9:selected=[selected[i] for i in np.linspace(0,len(selected)-1,9,dtype=int)]
            samples=[];thumbs=[]
            for frame in selected:
                si=next(i for i,s in enumerate(segments) if s['start_frame']<=frame<=s['end_frame']);s=segments[si]
                raw=decode_image(table[HEAD][frame].as_py(),source['root'])
                guidance=frame_geometry(native,frame,s,raw,segments);marked=render_guidance(raw,guidance)
                images={}
                for kind,rgb in [('raw',raw),('marked',marked)]:
                    name=f'{task}-{ep:02d}-{frame:04d}-{kind}.webp'
                    Image.fromarray(rgb).save(out/'images'/name,format='WEBP',quality=88,method=4)
                    images[kind]=name
                samples.append(dict(frame=frame,segment=si,images=images,guidance=guidance,
                    state14=[round(float(v),5) for v in state[frame]],action14=[round(float(v),5) for v in action[frame]]))
                thumbs.append(Image.fromarray(marked))
            for k in (0,len(thumbs)//2,len(thumbs)-1):
                tile=Image.new('RGB',(200,174),'white');tile.paste(thumbs[k].resize((200,150)),(0,24))
                ImageDraw.Draw(tile).text((3,3),f'ep{ep} f{selected[k]}',fill='black');rowtiles.append(tile)
            labelpath=D/'annotations'/task/f'episode_{ep:06d}.json'
            episodes.append(dict(episode=ep,reason=reason,frames=len(prompts),original_instruction=prompts[0],
                arms=list(signature(a)[0]),segments=segments,samples=samples,
                label_sha256=hashlib.sha256(labelpath.read_bytes()).hexdigest(),
                annotation_method=a['provenance']['method']))
        variants=collections.Counter(str(signature(a)) for a in labels)
        tasks.append(dict(task=task,title=zh[task],label_count=len(labels),
            execution_variants=[dict(signature=k,count=v) for k,v in variants.items()],episodes=episodes))
        strip=Image.new('RGB',(1800,202),'white');ImageDraw.Draw(strip).text((3,3),task,fill='black')
        for i,tile in enumerate(rowtiles):strip.paste(tile,(i*200,28))
        overview.append(strip)
        print(json.dumps(dict(task=task,episodes=[e['episode'] for e in episodes])),flush=True)
    data=dict(generated_at=time.time(),renderer='gr00t2-points-v1',tasks=tasks,
        selection='First episode; different arm/event sequence or duration; deterministic random third. No quality filtering.')
    (out/'gallery.json').write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')))
    for start in range(0,len(overview),5):
        sheet=Image.new('RGB',(1800,202*len(overview[start:start+5])),'white')
        for i,row in enumerate(overview[start:start+5]):sheet.paste(row,(0,202*i))
        sheet.save(out/f'overview-{start//5:02d}.jpg',quality=88)
    print(json.dumps(dict(output=str(out),tasks=len(tasks),episodes=sum(len(t['episodes']) for t in tasks),
        images=len(list((out/'images').glob('*.webp'))),json_bytes=(out/'gallery.json').stat().st_size)))

if __name__=='__main__':main()
