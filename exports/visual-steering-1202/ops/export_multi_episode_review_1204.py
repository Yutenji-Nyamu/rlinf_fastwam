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
from visual_guidance import render_guidance,guidance_language_hint
from review_frames import semantic_review_frames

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


def cleanup_boundary_frames(segments, native_indices, frame_count):
    """One before/after pair, not two extra frames for every physical event."""
    events=sorted({(int(e['native_frame']),e['arm'],e['kind'])
                   for s in segments for e in s.get('verified_events',[])})
    candidates=[]
    for at,arm,kind in events:
        if kind not in ('grasp','release'):continue
        frame=int(np.searchsorted(native_indices,at,side='left'))
        if not 0<frame<frame_count-1:continue
        transfer=(kind=='release' and any(other!=arm and k=='grasp' and t<=at
                                         for t,other,k in events))
        priority=3 if transfer else 2 if kind=='grasp' else 1
        note=('释放后清理' if transfer else '抓取完成清理' if kind=='grasp' else '释放后清理')
        candidates.append((-priority,at,frame,note))
    if not candidates:return {}
    _,_,frame,note=min(candidates)
    return {frame-1:note+'·前',frame+1:note+'·后'}

def main():
    out=B/'results/multi-episode-review-1204';(out/'images').mkdir(parents=True,exist_ok=True)
    old=ast.parse((B/'ops/export_label_gallery_1204.py').read_text())
    zh=next(ast.literal_eval(n.value) for n in old.body if isinstance(n,ast.Assign) and any(isinstance(v,ast.Name) and v.id=='ZH' for v in n.targets))
    manifest=json.loads((D/'source_manifest.json').read_text());tasks=[];overview=[]
    existing=json.loads((out/'gallery.json').read_text()) if (out/'gallery.json').exists() else {'tasks':[]}
    chosen={t['task']:[(e['episode'],e['reason']) for e in t['episodes']] for t in existing['tasks']}
    for config in sorted(manifest['sources'],key=lambda c:c['name']):
        task=config['name'];labels=[json.loads(p.read_text()) for p in sorted((D/'annotations'/task).glob('episode_*.json'))]
        assert len(labels)==50
        source=prepare_source(config);episodes=[];rowtiles=[]
        selected_labels=[(next(a for a in labels if a['episode_index']==ep),reason) for ep,reason in chosen[task]] if task in chosen else select(labels,task)
        for a,reason in selected_labels:
            ep=a['episode_index'];_,table,state,action,native,prompts=episode_data(config,source,ep)
            segments=validate_labels(a,task,ep,len(prompts))
            selected=semantic_review_frames(segments,len(prompts),native['indices'])
            # Every semantic stage stays visible. Sequential shake targets
            # each get one representative frame, rather than a frame selector.
            selected=sorted(set(selected)|{(p['start_frame']+p['end_frame'])//2
                for s in segments for p in s.get('spatial_targets',[]) if 'start_frame' in p and 'end_frame' in p})
            boundary_frames=cleanup_boundary_frames(segments,native['indices'],len(prompts))
            selected=sorted(set(selected)|set(boundary_frames))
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
                instruction=' '.join(x for x in (s['instruction'],guidance_language_hint(guidance)) if x)
                samples.append(dict(frame=frame,segment=si,images=images,guidance=guidance,instruction=instruction,
                    boundary_note=boundary_frames.get(frame),
                    state14=[round(float(v),5) for v in state[frame]],action14=[round(float(v),5) for v in action[frame]]))
                thumbs.append(Image.fromarray(marked))
            for k in (0,len(thumbs)//2,len(thumbs)-1):
                tile=Image.new('RGB',(200,174),'white');tile.paste(thumbs[k].resize((200,150)),(0,24))
                ImageDraw.Draw(tile).text((3,3),f'ep{ep} f{selected[k]}',fill='black');rowtiles.append(tile)
            labelpath=D/'annotations'/task/f'episode_{ep:06d}.json'
            review_version=None if a.get('visual_semantics_pending') or a.get('target_review_pending') else a.get('visual_review_version')
            reviewpath=D/'target-review-1205'/task/f'episode_{ep:06d}.json'
            review=json.loads(reviewpath.read_text()) if reviewpath.exists() else {}
            if review.get('version')!='task_goal_v4' or review.get('status')!='reviewed':review_version=None
            episodes.append(dict(episode=ep,reason=reason,frames=len(prompts),original_instruction=prompts[0],
                arms=list(signature(a)[0]),segments=segments,samples=samples,
                label_sha256=hashlib.sha256(labelpath.read_bytes()).hexdigest(),
                annotation_method=a['provenance']['method'],visual_review_version=review_version,
                review_status=review.get('status','pending'),
                goal_reviewed=review_version=='task_goal_v4'))
        variants=collections.Counter(str(signature(a)) for a in labels)
        tasks.append(dict(task=task,title=zh[task],label_count=len(labels),
            execution_variants=[dict(signature=k,count=v) for k,v in variants.items()],episodes=episodes,
            goal_reviewed_count=sum(e['goal_reviewed'] for e in episodes)))
        strip=Image.new('RGB',(1800,202),'white');ImageDraw.Draw(strip).text((3,3),task,fill='black')
        for i,tile in enumerate(rowtiles):strip.paste(tile,(i*200,28))
        overview.append(strip)
        print(json.dumps(dict(task=task,episodes=[e['episode'] for e in episodes])),flush=True)
    data=dict(generated_at=time.time(),renderer='gr00t2-points-v1',tasks=tasks,
        selection='First episode; different arm/event sequence or duration; deterministic random third. No quality filtering. All phase midpoints, every sequential target, and at most two extra cleanup-boundary frames.')
    (out/'gallery.json').write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')))
    for start in range(0,len(overview),5):
        sheet=Image.new('RGB',(1800,202*len(overview[start:start+5])),'white')
        for i,row in enumerate(overview[start:start+5]):sheet.paste(row,(0,202*i))
        sheet.save(out/f'overview-{start//5:02d}.jpg',quality=88)
    print(json.dumps(dict(output=str(out),tasks=len(tasks),episodes=sum(len(t['episodes']) for t in tasks),
        images=len(list((out/'images').glob('*.webp'))),json_bytes=(out/'gallery.json').stat().st_size)))

if __name__=='__main__':main()
