import hashlib,json,re
from pathlib import Path
b=Path(__file__).resolve().parents[1];root=b.parents[1]
d=root/'docs/rpent_robotwin_pi05/visual_steering_20261202'
s=json.loads((b/'public/current-delivery-1204.json').read_text(encoding='utf8'))
status_names={'natural_success':'自然成功','natural_failure':'自然失败','recovered':'恢复成功'}
collection_status='、'.join(f'{status_names.get(k,k)}{v}局' for k,v in s['collection']['statuses'].items())
rows='\n'.join([
 '| 项目 | 已完成／当前运行 |', '|---|---|',
 f"| 专家标签 | {s['labels']['complete']}/2500；剩余{2500-s['labels']['complete']}局续标 |",
 f"| 质量复查 | 首批{s['reviews']['initial_selected']}候选，已收到{s['reviews']['completed']}条复查结果；补帧/超时项续跑 |",
 f"| 自然采集 | 已留存{s['collection']['completed']}局：{collection_status}；总队列3200 |",
 '| 训练 | 两卡更新/保存/重载已通；正式一次SFT等待完整joint |',
 '| GRPO | 完整CP47暂停；独评最新CP40＝11/32 |',
 f"| GPU5/6 | {s['gpus'][0]['used_mib']/1024:.1f}/{s['gpus'][1]['used_mib']/1024:.1f}GiB，现场活跃率{s['gpus'][0]['utilization']}%/{s['gpus'][1]['utilization']}%；本任务计算/图形均在5/6 |",
 '| 磁盘 | Data2可用约7.8TB |'])
p=d/'17_CURRENT_DELIVERY_20261204.md';text=p.read_text(encoding='utf8')
text=re.sub(r'<!-- LIVE_BEGIN -->.*?<!-- LIVE_END -->',f"<!-- LIVE_BEGIN -->\n现场：**{s['local_time']}**。[完整回执](../../../exports/visual-steering-1202/public/current-delivery-1204.json)\n\n{rows}\n<!-- LIVE_END -->",text,flags=re.S)
text=text.replace('复查也需要检查。','复查也需要检查。',1)
needle='`beat_block_hammer/episode0` 则核实了左手抓锤、抬锤、对准红块敲击的三段；固定红块上的操作点在阶段起始仍有效。'
replacement=needle+' 本窗口逐帧查看倾倒样例时，还纠正了点描述中的“右侧桶沿”：实际图中点在可见桶沿左侧，改为不带错误左右词的“可见桶沿”；点坐标与动作指令保持。[纠正记录](../../../exports/visual-steering-1202/public/annotation-process/dump-point-adjudication.json)'
if '纠正记录' not in text:text=text.replace(needle,replacement)
p.write_text(text,encoding='utf8')
adjudication=json.loads((b/'public/annotation-process/dump-point-adjudication.json').read_text(encoding='utf-8-sig'))
for path in [root/'sites/robotwin50-label-review/dist/gallery.json',b/'public/annotation-process/process.json']:
 data=json.loads(path.read_text(encoding='utf8'))
 def update(x):
  if isinstance(x,dict):
   for k,v in list(x.items()):
    if k=='description' and v==adjudication['before']:x[k]=adjudication['after']
    else:update(v)
  elif isinstance(x,list):
   for v in x:update(v)
 # Preserve earlier model responses; update only the current label/gallery record.
 if 'examples' in data:
  for e in data['examples']:
   if e['task']=='dump_bin_bigbin':update(e['final_label']);e['main_window_adjudication']=adjudication
 else:update(data)
 path.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),encoding='utf8')
print(json.dumps(dict(snapshot=s['local_time'],labels=s['labels']['complete'],rollouts=s['collection']['completed'])))
