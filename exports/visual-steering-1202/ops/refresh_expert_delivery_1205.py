"""Refresh the live fields without replacing research notes or their references."""
import json
import re
from pathlib import Path


def main():
    workspace = Path(__file__).resolve().parents[3]
    public = workspace/'exports/visual-steering-1202/public'
    docs = workspace/'docs/rpent_robotwin_pi05/visual_steering_20261202'
    s = json.loads((public/'current-delivery-1205.json').read_text(encoding='utf8'))
    p = json.loads((public/'progress-generalization-1205.json').read_text(encoding='utf8'))
    c = s['collection']; counts = c['statuses']; total=c['total']
    reviewed = s['review']['current_render_reviewed']
    brief = (f"{s['local_time']}，已记录 {total}/3200 个预定回合。其中自然成功 {counts.get('natural_success',0)}，"
             f"恢复成功 {counts.get('recovered',0)}，真实失败 {counts.get('natural_failure',0)}"
             f"（其中 {c['deferred_recovery']} 条排队恢复），设施跳过 {counts.get('infrastructure_skipped',0)}。"
             f"专家复核 {reviewed}/2500。")
    gpu = '，'.join(f"{g['index']} 卡 {g['used_mib']/1024:.1f} GiB、{g['utilization']}%" for g in s['gpus'])
    speed = next(w['per_hour'] for w in p['windows'] if w['hours']==2)
    gpu_text = (f"自然采集每卡 16 环境，后续恢复每卡最多 10 环境。此时 {gpu}。"
                f"最近两小时记录 {speed:.1f} 回合/小时。")
    if speed:gpu_text += f"按此速度，剩余自然采集约 {(3200-total)/speed:.1f} 小时，后续恢复另计。"
    disk_text = '，'.join(f"{k} 余 {s['disks'][k]['free_gib']:.0f} GiB" for k in ['/home','/data','/data2'])
    fields = {'collection-snapshot':brief,'gpu-snapshot':gpu_text+' '+disk_text+'。'}
    for path in [docs/'21_DELIVERY_20261205.md',docs/'27_INTERNAL_HANDOFF_20261205.md',workspace/'HANDOFF.md']:
        if not path.is_file():continue
        text = path.read_text(encoding='utf8')
        for key,value in fields.items():
            pattern = r'(<!-- '+key+r' -->).*?(<!-- /'+key+r' -->)'
            text = re.sub(pattern,lambda m:m[1]+'\n'+value+'\n'+m[2],text,flags=re.S)
        path.write_text(text,encoding='utf8')
    print(brief)


if __name__=='__main__':main()
