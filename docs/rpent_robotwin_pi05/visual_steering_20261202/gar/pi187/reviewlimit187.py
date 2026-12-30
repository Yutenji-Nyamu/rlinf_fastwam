"""Bounded review v3. Count decisions, not generated candidates. Preserve a first look for future blocks."""
def budget(step,limit,used,version=1,total=10):
    if not 0<=step<limit or used<0:raise ValueError("invalid review state")
    reserve=(limit-step-1)//160
    here=min(3,total-(used-version+1)-reserve)
    if not 1<=version<=here:raise ValueError("review budget exhausted")
    return dict(block_max=3,episode_max=total,block_call=version,episode_call=used+1,
                remaining_here=here-version,remaining_total=total-used-1,reserved_future=reserve)
def feedback(status,repeat,changed,rejected):
    if status=='unchanged_invalid':return '本次要求均未生效，仍显示上一有效稿。查看被退回的目标，改为可达位置或放松非必要腕姿。'
    if repeat:return '重复了上次要求。若仍需调整，换一个关键时刻或目标，避免原样重复。'
    if not changed:return '新稿几乎没变。若风险仍明确，可换更早的时刻或增加一个相邻引导点；若已能推进可接受执行。'
    if rejected:return '部分要求未通过，其他组已用于重画。'
    return '已按有效要求重画。'
def decision(info):
    assert 1<=info['episode_call']<=info['episode_max']==10
    assert 1<=info['block_call']<=info['block_max']==3
    return (f"每段最多 3 次，整局最多 10 次。本段第 {info['block_call']} 次，整局第 {info['episode_call']} 次。"
            f"本次之后本段还能审 {info['remaining_here']} 次，整局还剩 {info['remaining_total']} 次，其中给后续段保留 {info['reserved_future']} 次。"
            "GAR 草稿是接下来 160 步的计划。accept 立即执行；edit 用所给目标重新生成，重画不推进现场。"
            "本段余量为零时直接执行最后有效稿，否则你可以再审。能推进就接受，无需用完次数。"
            "只指定位置时先沿用草稿腕姿，必要时允许调整。明确指定的姿态不放松。若只需途经某处，给位置即可。抓取或持物时若腕姿关键，明确给出旋转，并检查反馈里的腕姿变化。"
            "同一只手同一时刻的位姿和开合成组生效，失败不会撤销其他时刻。检查上次反馈，再决定接受或修正。"
            "先找能从当前画面和动作共同验证的具体错误。弧线大、换腕、短暂停留本身不足以判错。"
            "抓取对准、夹持与放置时序合理就接受。若有风险，优先只改出错的手和阶段，在新稿复核是否破坏原来的抓放。")
