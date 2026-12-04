"""Refresh only the latest snapshot and public receipts; preserve authored text."""
import json,re
from pathlib import Path
B=Path(__file__).resolve().parents[1]
bundle=json.loads((B/'private/round-delivery-1204.json').read_text(encoding='utf8'))
for name,value in bundle.items():
    assert Path(name).name==name and name.endswith('.json')
    (B/'public'/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
x=bundle['current-delivery-1204.json']; c=x['collection']['statuses']; reviews=x['reviews']
p=B.parents[1]/'docs/rpent_robotwin_pi05/visual_steering_20261202/17_CURRENT_DELIVERY_20261204.md'
status=bundle['collection-parallel-v2-status-1204.json']
gpu='；'.join(f"{g['index']}卡 {g['used_mib']/1024:.1f}GiB、活跃率{g['utilization']}%" for g in x['gpus'])
live=f'''<!-- LIVE_BEGIN -->
现场：**{x['local_time']}**。[回执](../../../exports/visual-steering-1202/public/current-delivery-1204.json)

| 项目 | 当前状态 |
|---|---|
| 专家标签 | 2500/2500；50任务各50局，全部统一两类点语义 |
| 质量复查 | 首批{reviews['initial_selected']}候选已结束；含主窗口裁定共{reviews['completed']}条记录、{reviews['changed']}条修订 |
| 自然采集 | 自然成功{c.get('natural_success',0)}局、自然失败{c.get('natural_failure',0)}局、已恢复{c.get('recovered',0)}局；50×64队列运行 |
| 资源 | 采集每卡8环境，实测约60GiB/卡；当前{gpu}，随采集/恢复阶段变化 |
| 训练 | 一份joint、一次SFT；正式训练等待采集与标注完成 |
| GRPO | CP47保留；终点1/0新实验已排到视觉SFT与50任务评价之后 |
<!-- LIVE_END -->'''
text=p.read_text(encoding='utf8')
text,count=re.subn(r'<!-- LIVE_BEGIN -->.*?<!-- LIVE_END -->',lambda _:live,text,flags=re.S)
assert count==1
p.write_text(text,encoding='utf8')
print(json.dumps(dict(time=x['local_time'],collection=c,labels=x['labels']['complete']),ensure_ascii=False))
