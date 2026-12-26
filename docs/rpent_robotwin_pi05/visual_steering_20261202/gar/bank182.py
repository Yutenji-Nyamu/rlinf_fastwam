"""Prepare just the four selected 192-scene banks, on both cards. No policy is loaded."""
import sys,json,fcntl,os,time,subprocess,traceback
from pathlib import Path
A=Path(__file__).resolve().parent;S=A.parent/'multi181'
sys.path.insert(0,str(S))
import queue181 as q
import screen181 as s
# Use the previous exact screen implementation. Each batch belongs to the current research job.
q.D=A
s.D=A
def main():
    from language182 import stage
    stage()
    names=q.read(S/'order.json')[:5]
    assert names[1:]==['handover_block','place_can_basket','place_cans_plasticbox','scan_object']
    assert q.read(S/'current.json')['phase']=='paused' and (S/'pause').exists()
    capture=A.parent/'round181order/capture6_done.json'
    if '--after-film' in sys.argv:
        with (A/'frames.lock').open('a+')as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
        if q.stopped():return
    while not capture.exists() or q.read(capture).get('captured')!=78 or any(g[1]>512 for g in q.resources()['gpu']):
        if q.stopped():return
        time.sleep(8)
    q.ensure=lambda card:None
    def available(card):return next(row[1] for row in q.resources()['gpu'] if row[0]==card)<512
    q.available=available
    for name in names[1:]:
        folder=S/'tasks'/name
        seeds=[r['seed'] for r in q.read(folder/'training.json')]
        order=seeds+list(range(max(seeds)+1,max(seeds)+8001))
        while not (folder/'bank.json').exists() and not s.freeze(folder):
            if q.stopped():return
            while not all(available(k)for k in (5,6)):time.sleep(6)
            done,ok=q.nscreen(folder)
            jobs=[i for i in order if not (folder/'screen'/f'{i}.json').exists()]
            if not jobs:raise RuntimeError('Need more expert seeds for '+name)
            budget=max(240,min(1500,round(1.4*(192-min(191,ok))*(done+65)/(ok+50))))
            # Measured native planning also retains cuRobo; no resident policy is needed.
            # The first handover wave measured about 2.8 GiB per expert.
            q.wave(folder,'screen',jobs[:budget],int(os.environ.get('GAR_SCREEN_LANES','12')))
            if (folder/'bank.json').exists():break
            if q.nscreen(folder)[0]==done and not q.stopped():raise RuntimeError('Screening stopped, inspect '+name)
        bank=q.read(folder/'bank.json')
        assert bank['task']==name and len(set(bank['seeds']))==192 and q.digest(bank['by_seed'])==bank['sha256']
        q.record(task=name,phase='bank',seeds=192,seen=len(bank['training_scene_overlap']),sha256=bank['sha256'])
    q.record(phase='all_banks',tasks=5,scenes=960)
if __name__=='__main__':
    with (A/'bank.lock').open('a+')as f:
        fcntl.flock(f,fcntl.LOCK_NB|fcntl.LOCK_EX)
        main()
