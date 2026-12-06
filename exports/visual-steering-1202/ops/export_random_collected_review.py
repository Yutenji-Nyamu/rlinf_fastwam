"""Publish sampled trajectories from the actual marked training parquet to the local gallery."""
import html
import json
from pathlib import Path
import random
import sys
import tarfile

import pyarrow.parquet as pq
from PIL import Image, ImageDraw
from random_collected_review import BASE, OUT, read

sys.path.insert(0,str(BASE/'data'))
from build_visual_pair import HEAD, decode_image
from review_versions import review_is_current
from recovery_execution import recorded_execution_evidence, terminal_attempt

DEST=BASE/'results'/'random-collected-1206';DEST.mkdir(exist_ok=True)
TITLES={'put_bottles_dustbin':'三瓶入桶','click_alarmclock':'按闹钟','stamp_seal':'盖章',
        'handover_mic':'交接麦克风','blocks_ranking_size':'按大小排列积木'}
NAMES={'natural_success':'自然成功','recovered':'真实失败后恢复成功'}
STYLE='''body{margin:0 auto;padding:18px;max-width:1380px;background:#17212b;color:#f4f7fa;font:16px/1.5 system-ui,sans-serif} a{color:#9fdaff}nav{display:flex;flex-wrap:wrap;align-items:center;gap:10px}nav a,button{border:1px solid #607b90;border-radius:5px;padding:4px 9px;color:#def;background:#253947;text-decoration:none}nav a[aria-current]{background:#165990;color:white}h1{font-size:24px}figure{margin:0;background:#22313e;border-radius:5px;overflow:hidden}figure img{width:100%;display:block}figcaption{padding:7px 10px}figcaption small{color:#c6d4de} .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,310px),1fr));gap:12px}p{margin:6px 0 12px}header{margin-bottom:14px}'''
def encode(img,path):
    img.save(path,format='WEBP',quality=89)

def command_roles(request):
    guide=request or {}
    kinds={p['kind'] for p in guide.get('event_points',[])}
    source=bool(kinds & {'source','contact','grasp'} or guide.get('grasp'))
    target=bool(kinds & {'target','release'} or guide.get('release'))
    return source,target

def failed_examples():
    chosen=[('beat_block_hammer',100001),('handover_mic',100003)]
    rng=random.Random(20261206)
    for task in ('scan_object','handover_block'):
        paths=sorted((OUT.parent/'natural-rollouts'/task).glob('seed-*/done.json'))
        pool=[]
        for path in paths:
            case=read(path)
            if case['status'] in ('natural_failure','recovered') and case.get('policy_actions',0)>0 and case.get('policy_run'):
                pool.append(case['seed'])
        if pool:
            chosen.append((task,rng.choice(pool)))
    return chosen

def export_failure(task,seed):
    import numpy as np
    sys.path.insert(0,str(BASE/'inference'))
    from visual_guidance import normalize_guidance, render_guidance
    root=OUT.parent/'natural-rollouts'/task/('seed-'+str(seed))
    case=read(root/'done.json');failure=case.get('failure') or {}
    if case['status'] not in ('natural_failure','recovered') or not case.get('policy_run'):
        return None
    steps=Path(case['policy_run'])/'native_steps/policy'
    records,_=terminal_attempt([json.loads(v) for v in (steps/'steps.jsonl').read_text().splitlines()])
    assert records[-1]['episode_status']['eval_success'] is False and len(records)==case['policy_actions']
    intervention=failure.get('prefix_steps') if failure.get('source')=='actual_policy_failure' else None
    onset=min(intervention,len(records)-1) if intervention is not None else len(records)//2
    commands=recorded_execution_evidence(Path(case['policy_run']),records)['recorded_policy_commands']
    command_at=next(i for i,c in enumerate(commands) if c['start_frame']<=onset<=c['end_frame'])
    frames={0,onset//2,onset,len(records)-1,commands[command_at]['start_frame']}
    if command_at:
        frames.add(commands[command_at-1]['end_frame'])
    if command_at+1<len(commands):
        frames.add(commands[command_at+1]['start_frame'])
    frames=sorted(frames)
    name=f'natural_failure-{task}-{seed}';folder=DEST/name;folder.mkdir(exist_ok=True)
    samples=[]
    for f in frames:
        record=records[f]
        segment=next(i for i,c in enumerate(commands) if c['start_frame']<=f<=c['end_frame'])
        relative=f'new-samples/{name}/'
        with np.load(steps/record['arrays'],allow_pickle=False) as data:
            head=data['head']
            encode(Image.fromarray(head),folder/f'{f}-raw.webp')
            views=dict(raw=relative+f'{f}-raw.webp')
            request=record.get('requested_policy_guidance')
            guidance=normalize_guidance(request,head.shape) if request else {}
            if guidance:
                encode(Image.fromarray(render_guidance(head,guidance)),folder/f'{f}-marked.webp')
                views['marked']=relative+f'{f}-marked.webp'
            samples.append(dict(frame=f,segment=segment,instruction=commands[segment]['instruction'],
                origin='执行时请求的点' if guidance.get('event_points') or guidance.get('grasp') or guidance.get('release') else '本次指令没有点',
                state14=data['qpos_target14'].tolist(),action14=data['action14'].tolist(),images=views,guidance=guidance,
                boundary_note='环境判失败' if f==len(records)-1 else '选定的恢复介入帧' if f==onset and intervention is not None else ''))
    stages=[dict(semantic_phase=f'在线指令 {i+1}',start_frame=c['start_frame'],end_frame=c['end_frame'])
            for i,c in enumerate(commands)]
    roles=[command_roles(c['requested_guidance']) for c in commands]
    result=dict(task=task,seed=seed,status='natural_failure',name=name,frames=len(records),preview_frames=frames,
                commands=len(stages),commands_with_source=sum(s for s,t in roles),commands_with_target=sum(t for s,t in roles),
                intervention_frame=onset if intervention is not None else None,frames_with_recorded_points=sum(s['origin']=='执行时请求的点' for s in samples))
    reason=failure.get('failure_mode') or f'仿真在第 {len(records)} 个动作结束，任务成功判定为 false。失败原因待定位。'
    (folder/'trajectory.json').write_text(json.dumps(dict(**result,original_instruction=records[0].get('original_instruction',''),
        reason=reason,segments=stages,samples=samples),ensure_ascii=False))
    return result

def make(row):
    root=OUT/row['name'];cfg=read(root/'source_manifest.json')['sources'][0];name=row['task'];label=read(root/'annotations'/name/'episode_000000.json');review=read(root/'target-review-1205'/name/'episode_000000.json')
    assert review_is_current(review,label,cfg)
    joint=root/read(root/'finished.json').get('joint_directory','joint')
    rel=Path('data/chunk-000/episode_000000.parquet'); raw=pq.read_table(Path(cfg['canonical_root'])/rel);marked=pq.read_table(joint/rel)
    for field in ('observation.state','action','observation.images.cam_left_wrist','observation.images.cam_right_wrist'):
        assert raw.column(field).equals(marked.column(field))
    labels=[json.loads(line) for line in (joint/'labels/episode_000000.jsonl').read_text().splitlines()]
    case=read(root/'selected.json')['episodes'][0];prefix=None
    if row['status']=='recovered':
        run=Path(case['recovery_run']);prefix=sum(1 for _ in (run/'native_steps/prefix_replay/steps.jsonl').open()) if (run/'native_steps/prefix_replay/steps.jsonl').is_file() else 0
    stages=label['segments'];frames={0,marked.num_rows-1,*[(s['start_frame']+s['end_frame'])//2 for s in stages]}
    # Expose each actual change of acting hand or repaired action at its boundary.
    if review.get('recorded_contact',{}).get('status')=='measured':
        frames.update(s['start_frame'] for s in stages)
    if prefix is not None:frames.update(i for i in (prefix-1,prefix) if 0<=i<marked.num_rows)
    sub=DEST/row['name'];sub.mkdir(exist_ok=True);pics=[];tiles=[];samples=[]
    for f in sorted(frames):
        stage=next(s for s in stages if s['start_frame']<=f<=s['end_frame']); idx=stages.index(stage)+1
        for col,table,where in [('raw',raw,Path(cfg['canonical_root'])),('marked',marked,joint)]:
            im=Image.fromarray(decode_image(table[HEAD][f].as_py(),where));im.thumbnail((512,384),Image.Resampling.LANCZOS);encode(im,sub/f'{f}-{col}.webp')
            if col=='marked':
                im.thumbnail((180,135),Image.Resampling.LANCZOS);tiles.append((f,im.copy()))
        origin=(' · 原前缀' if f<prefix else ' · 恢复动作') if prefix is not None else ''
        assert labels[f]['frame_index']==f
        samples.append(dict(frame=f,segment=idx-1,instruction=labels[f]['instruction'],
                            guidance=labels[f]['guidance'],origin=origin.removeprefix(' · '),
                            state14=raw['observation.state'][f].as_py(),action14=raw['action'][f].as_py(),
                            images={view:f'new-samples/{row["name"]}/{f}-{view}.webp' for view in ('raw','marked')}))
        pics.append(f'<figure><img src="{f}-marked.webp" data-raw="{f}-raw.webp" data-marked="{f}-marked.webp" alt="第{f}帧"><figcaption><b>第 {f} 帧{origin}</b><br><small>第 {idx} 段 · {stage["start_frame"]}–{stage["end_frame"]}</small><br>{html.escape(labels[f]["instruction"])}</figcaption></figure>')
    contact=Image.new('RGB',(min(5,len(tiles))*180,((len(tiles)+4)//5)*154),'white');dc=ImageDraw.Draw(contact)
    for i,(f,im) in enumerate(tiles):
        x=i%5*180;y=i//5*154;contact.paste(im,(x,y));dc.text((x+4,y+135),str(f),fill='black')
    contact.save(sub/'overview.jpg',quality=87)
    assert len(labels)==marked.num_rows
    info=dict(**row,frames=marked.num_rows,stages=len(stages),preview_frames=sorted(frames),prefix=prefix,teacher_frames=(marked.num_rows-prefix if prefix is not None else None),state_action_wrists_equal=True)
    (sub/'trajectory.json').write_text(json.dumps(dict(**info,original_instruction=labels[0]['original_instruction'],
        segments=[{k:s.get(k,'') for k in ('semantic_phase','instruction')} for s in stages],samples=samples),ensure_ascii=False))
    return info,pics

def main():
    rows=[r for filename in ('draw.json','followup-draw.json','contact-audit-draw.json','repeated-scan-review.json') if (OUT/filename).is_file() for r in read(OUT/filename)['draw']]
    TITLES.update({r['task']:TITLES.get(r['task'],r['task']) for r in rows})
    done={r['name']:make(r) for r in rows if (OUT/r['name']/'finished.json').is_file()}
    names=list(done)
    for key,(info,pics) in done.items():
        nav=[]
        for status in NAMES:
            nav.append('<b>'+NAMES[status]+'</b>')
            for r in rows:
                if r['status']!=status or r['name'] not in done:continue
                current=' aria-current="page"' if r['name']==key else ''
                nav.append(f'<a href="../{r["name"]}/index.html"{current}>{TITLES.get(r["task"],r["task"])}</a>')
        summary=f'{info["frames"]} 个实际动作 · {info["stages"]} 个阶段 · seed {info["seed"]}'
        if info['prefix'] is not None:summary+=f' · 原前缀 {info["prefix"]} 帧＋成功修复 {info["teacher_frames"]} 帧'
        data=f'<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{TITLES[info["task"]]} · 新采标注</title><style>{STYLE}</style><header><a href="../../status.html">采集状态与 GRPO 曲线</a> · <a href="../../index.html">专家数据</a><h1>{NAMES[info["status"]]} · {TITLES[info["task"]]}</h1><nav>{" ".join(nav)}</nav><p>{summary}</p><p>● 抓取或接触部位　＋ 当前到达或作用目标　左手洋红 · 右手青色　<button type="button" onclick="let on=this.dataset.raw!==\'1\';document.querySelectorAll(\'figure img\').forEach(x=>x.src=on?x.dataset.raw:x.dataset.marked);this.dataset.raw=on?\'1\':\'0\';this.textContent=on?\'看标记图\':\'看原图\'">看原图</button></p></header><main class="grid">{"".join(pics)}</main></html>'
        (DEST/key/'index.html').write_text(data,encoding='utf8')
    if not names:raise RuntimeError('no reviewed samples')
    (DEST/'index.html').write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0; url='+names[0]+'/index.html"><a href="'+names[0]+'/index.html">查看随机样例</a>')
    (DEST/'review.json').write_text(json.dumps([item[0] for item in done.values()],ensure_ascii=False,indent=2))
    failed=[row for task,seed in failed_examples()
            if (row:=export_failure(task,seed))]
    (DEST/'failure-review.json').write_text(json.dumps(failed,ensure_ascii=False,indent=2))
    archive=BASE/'results/random-collected-1206.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for f in sorted(DEST.rglob('*')):
            if f.is_file():tar.add(f,arcname=str(f.relative_to(DEST)))
    print(json.dumps(dict(samples=len(names),frames=sum(item[0]['frames'] for item in done.values()),bytes=archive.stat().st_size)))
if __name__=='__main__':main()
