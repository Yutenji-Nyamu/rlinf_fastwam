"""Concise receipts without user paths, responses, model weights or raw images."""
import json,time,statistics as stats,numpy as np
from midwatch187 import F,CK,T,R,read,Q,MID
from volumes187 import sample
from economy187 import splits
import mid187
def collect():
    old=T.parent/'joint/follow/180000.npz'
    tiny=R/'test-mid-cpu/result.npz'
    with np.load(old)as aa,np.load(tiny)as bb:
        assert len(bb.files)==188 and len(aa.files)==3215
        eq=sum(np.array_equal(aa[v],bb[v])for v in bb.files)
    short=read(tiny.with_suffix('.json'))['rows']
    full={r['name']:r for r in read(old.with_suffix('.json'))['rows']}
    assert len(short)==48 and all(full[r['name']]==r for r in short)
    groups=read(T/'joint185/draws64.json')['edges']
    fp=sample()
    stat=[json.loads(l)for l in (R/'a60fresh.log').read_text().splitlines() if l.startswith('{')]
    g=np.asarray([r['cards']for r in stat])
    s=[read(CK/f'train143-{k}.json')for k in (0,1)]
    logs=splits()
    latest=logs[-1]
    live=read(F/'foreground.json')
    assert read(T/'queued.json')['order']==read(F/'priority.json')['schedule']==read(Q)['order']
    assert all(e['teacher_maps']==784 and '/data2'+'/'not in e for e in fp['measured'].values())
    saved=read(CK/'retention118.json')['latest']
    assert read(CK/f'checkpoints/global_step_{saved}/size_complete.json')['step']==saved
    return dict(asof=time.strftime('%Y-%m-%d %H:%M:%S'),last=latest['last'],latest_checkpoint=saved,
        queues_agree=True,mid=read(MID/'dispatch.json')['state'],preflight=read(R/'profile16.json')['state'],
        plan=mid187.plan(),harness=dict(ck=180000,rows=len(short),inputs=len(full),consistent=eq,candidates=len(bb.files),gain_half=sum(r['gain']>=.5 for r in short)),
        efficiency=dict(steady_sec=latest['mean'],recent100=latest['last100'],save=latest['save'],collect=read(T/'production/completed0.json'),
            rebuild=live.get('fill_s'),samples=len(stat),from_to=[stat[0]['step'],stat[-1]['step']],mean_util=g[:,:,2].mean(0).tolist(),
            used_mib=g[:,:,1].max(0).tolist(),available_min=min(r['host_avail_gib']for r in stat),
            majflt_deltas=[b['majflt']-a['majflt'] for a,b in zip(stat[0]['measured'].values(),stat[-1]['measured'].values())] if list(stat[0]['measured'])==list(stat[-1]['measured'])else []),
        train=[dict(step=r['step'],hits=r['cache']['recent_hits'],n=r['cache']['recent_batches'],conflicts=r['cache']['conflicts'],loss=r['aux185'])for r in s],
        nvme=dict(teachers=[r['teacher_maps']for r in fp['measured'].values()],free_gib=fp['available_gib'],
        marked={k:read(R/'pressure76.json')[k]for k in ['done','pending','action','threshold','bytes_left']}))
if __name__=='__main__':print(json.dumps(collect()))
