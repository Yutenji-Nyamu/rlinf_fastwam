"""A local multi-frame page for two actual policy failures and successful recoveries."""
import html,json,sys,tarfile,time
from pathlib import Path
import numpy as np
from PIL import Image
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');O=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50/natural-recovery-examples-1205')
sys.path[:0]=[str(B/'data'),str(B/'inference')]
from robotwin50_pipeline import episode_data,frame_geometry
from build_visual_pair import prepare_source,decode_image,HEAD
from visual_guidance import render_guidance,guidance_language_hint
out=B/'results/natural-recovery-gallery-1205';out.mkdir(exist_ok=True)
manifest=json.loads((O/'source_manifest.json').read_text());selected=json.loads((O/'selected-collection.json').read_text())['episodes']
sections=[];records=[];titles={'beat_block_hammer':'锤头未对准方块 → 调整工具接触后成功','grab_roller':'单手抓持未完成任务 → 补齐左手抓持后成功'}
esc=lambda value:html.escape(str(value))
for c in manifest['sources']:
 task=c['name'];row=next(r for r in selected if r['task']==task);run=Path(row['recovery_run'])
 label=json.loads((O/'annotations'/task/'episode_000000.json').read_text())
 assert label.get('visual_review_version')=='task_goal_v4' and not label.get('target_review_pending')
 source=prepare_source(c);_,table,state,action,native,prompts=episode_data(c,source,0);segments=label['segments']
 frames=sorted({0,len(prompts)-1,*[(s['start_frame']+s['end_frame'])//2 for s in segments]})
 figures=[];samples=[]
 failure_tape=sorted((Path(row['policy_run'])/'native_steps/policy').glob('step-*.npz'))
 with np.load(failure_tape[-1],allow_pickle=False) as a:Image.fromarray(a['head']).save(out/f'{task}-failure.webp',quality=88)
 for f in frames:
  s=next(s for s in segments if s['start_frame']<=f<=s['end_frame']);raw=decode_image(table[HEAD][f].as_py(),source['root'])
  guidance=frame_geometry(native,f,s,raw,segments);image=f'{task}-{f:05d}.webp'
  Image.fromarray(render_guidance(raw,guidance)).save(out/image,quality=88)
  text=' '.join(x for x in [s['instruction'],guidance_language_hint(guidance)] if x)
  sample=dict(frame=f,instruction=text,guidance=guidance,state14=state[f].tolist(),action14=action[f].tolist());samples.append(sample)
  figures.append(f'<figure><img loading="lazy" src="{image}"><figcaption>第{f}帧 · {esc(s["semantic_phase"])}</figcaption><p>{esc(text)}</p><details><summary>点来源与状态/动作</summary><pre>{esc(json.dumps(sample,ensure_ascii=False,indent=2))}</pre></details></figure>')
 prefix=len((run/'native_steps/prefix_replay/steps.jsonl').read_text().splitlines());teacher=len((run/'native_steps/teacher/steps.jsonl').read_text().splitlines())
 program=(run/'teacher_program.executed.py').read_text();(out/f'{task}-teacher.py').write_text(program)
 execution=json.loads((O/'requests'/task/'episode_000000.json').read_text())['execution_context']
 record=dict(task=task,seed=row['seed'],failure=row['failure'],policy_actions=row['policy_actions'],prefix_actions=prefix,teacher_actions=teacher,successful=True,executed_tool_spans=execution.get('executed_tool_spans',[]),annotation=label,samples=samples)
 records.append(record);(out/f'{task}-data.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
 sections.append(f'<section><h2>{esc(titles[task])}</h2><p>seed {row["seed"]}；原策略执行{row["policy_actions"]}动作未完成。重放前缀{prefix}动作，实际恢复{teacher}动作，原生成功。训练保留该前缀＋成功恢复段。</p><details><summary>原失败终态与判定</summary><img class="failure" src="{task}-failure.webp"><p>{esc(row["failure"]["failure_mode"])}</p></details><p><a href="{task}-teacher.py">实际执行的恢复程序</a> · <a href="{task}-data.json">完整标签与数值</a></p><div class="frames">{"".join(figures)}</div></section>')
page='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>真实失败恢复样例</title><style>body{font:16px/1.6 system-ui;background:#f4f6f8;color:#17232f;margin:0}main{max-width:1400px;margin:auto;padding:24px}section{background:white;padding:20px;margin:20px 0}h1{font-size:26px}h2{font-size:21px}.frames{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}figure{margin:0}img{width:100%;height:auto}.failure{max-width:480px}pre{white-space:pre-wrap;font-size:12px}a,summary{color:#185fa5}@media(max-width:1000px){.frames{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:600px){.frames{grid-template-columns:1fr}}</style><main><a href="../">← 50任务专家标注</a><h1>真实推理失败 → 程序恢复 → 同一种视觉语言标签</h1><p>这两条来自已采集的自然失败。原失败只用于定位与恢复；成功前缀和实际恢复动作进入训练。圆点为操作对象，十字为当前到达或作用目标。</p>'''+''.join(sections)+'</main></html>'
(out/'index.html').write_text(page)
summary=dict(time=time.time(),cases=[{k:r[k] for k in ['task','seed','policy_actions','prefix_actions','teacher_actions','successful']} for r in records],frames=sum(len(r['samples']) for r in records),source='actual_policy_failure',labels='task_goal_v4')
(out/'summary.json').write_text(json.dumps(summary,indent=2))
current_files={'index.html','summary.json'}
for r in records:
 task=r['task'];current_files.update([f'{task}-failure.webp',f'{task}-teacher.py',f'{task}-data.json'])
 current_files.update(f'{task}-{s["frame"]:05d}.webp' for s in r['samples'])
with tarfile.open(B/'results/natural-recovery-gallery-1205.tar.gz','w:gz') as tar:
 for name in sorted(current_files):tar.add(out/name,arcname=name)
print(json.dumps(summary))
