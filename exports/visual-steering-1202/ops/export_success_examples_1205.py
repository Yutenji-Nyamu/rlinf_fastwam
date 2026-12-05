"""Render three new natural successes through the same labels and drawing function."""
import html,json,sys,tarfile,time
from pathlib import Path
from PIL import Image
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');O=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50/natural-success-examples-1205')
sys.path[:0]=[str(B/'data'),str(B/'inference')]
from robotwin50_pipeline import episode_data,frame_geometry
from build_visual_pair import prepare_source,decode_image,HEAD
from visual_guidance import render_guidance,guidance_language_hint
from review_frames import semantic_review_frames
from review_versions import review_is_current
out=B/'results/natural-success-gallery-1205';out.mkdir(exist_ok=True)
manifest=json.loads((O/'source_manifest.json').read_text());selected=json.loads((O/'selected-collection.json').read_text())['episodes']
sections=[];records=[];esc=lambda v:html.escape(str(v))
for c in manifest['sources']:
 task=c['name'];row=next(r for r in selected if r['task']==task)
 label=json.loads((O/'annotations'/task/'episode_000000.json').read_text())
 reviewed=json.loads((O/'target-review-1205'/task/'episode_000000.json').read_text())
 assert review_is_current(reviewed,label,c)
 source=prepare_source(c);_,table,state,action,native,prompts=episode_data(c,source,0)
 figures=[];samples=[]
 for f in semantic_review_frames(label['segments'],len(prompts),native['indices']):
  s=next(s for s in label['segments'] if s['start_frame']<=f<=s['end_frame'])
  raw=decode_image(table[HEAD][f].as_py(),source['root']);g=frame_geometry(native,f,s,raw,label['segments'])
  name=f'{task}-{f:05d}.webp';Image.fromarray(render_guidance(raw,g)).save(out/name,quality=88)
  text=' '.join(x for x in [s['instruction'],guidance_language_hint(g)] if x)
  sample=dict(frame=f,instruction=text,guidance=g,state14=state[f].tolist(),action14=action[f].tolist());samples.append(sample)
  figures.append(f'<figure><img loading="lazy" src="{name}"><figcaption>第{f}帧 · {esc(s["semantic_phase"])}</figcaption><p>{esc(text)}</p><details><summary>点与状态/动作</summary><pre>{esc(json.dumps(sample,ensure_ascii=False,indent=2))}</pre></details></figure>')
 record=dict(task=task,seed=row['seed'],policy_actions=row['policy_actions'],source='actual_policy_natural_success',label=label,samples=samples)
 records.append(record);(out/f'{task}.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
 sections.append(f'<section><h2>{esc(task)} · seed {row["seed"]}</h2><p>真实策略执行{row["policy_actions"]}动作，原生成功；同一条实际轨迹重新标注，非专家重放。</p><a href="{task}.json">标签和数值</a><div class="frames">{"".join(figures)}</div></section>')
 page='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>新增自然成功样例</title><style>body{font:16px/1.6 system-ui;background:#f4f6f8;color:#17232f;margin:0}main{max-width:1400px;margin:auto;padding:24px}section{background:white;padding:20px;margin:20px 0}.frames{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}figure{margin:0}img{width:100%;height:auto}pre{white-space:pre-wrap;font-size:12px}a,summary{color:#185fa5}@media(max-width:1000px){.frames{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:600px){.frames{grid-template-columns:1fr}}</style><main><a href="../">← 50任务专家标注</a> · <a href="../recovery/">真实失败恢复</a><h1>新增自然成功：实际执行 → 逐轨迹标注 → 同一绘图器</h1><p>本页是3条小样例；其余新采数据的离线标注仍在后续队列。左洋红、右青；圆点待抓/接触，十字当前目标。原状态和动作保留。</p>'''+''.join(sections)+'</main></html>'
 (out/'index.html').write_text(page)
summary=dict(time=time.time(),cases=[{k:r[k] for k in ['task','seed','policy_actions','source']} for r in records],frames=sum(len(r['samples']) for r in records),labels='task_goal_v4')
(out/'summary.json').write_text(json.dumps(summary,indent=2))
with tarfile.open(B/'results/natural-success-gallery-1205.tar.gz','w:gz') as tar:
 for p in out.iterdir():tar.add(p,arcname=p.name)
print(json.dumps(summary))
