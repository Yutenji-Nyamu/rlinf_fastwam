"""Replay the two-device finish barrier with savings on one component at a time."""
import json
from pathlib import Path
from statistics import mean
import sys


def calc(folder):
    log = json.loads((folder/'sim-93.json').read_bytes())
    de = json.loads((folder/'sim-80.json').read_bytes())['evaluation']
    de_times = de['wall']
    assert len(de_times)==len(de['cycles'])==3
    wall = sum(de_times)
    def de_fraction(k):
        return round(.05*wall/sum(r[k] for r in de['cycles']),5)
    updates, waves = log['rows'], log['waves']
    assert len(updates)==8 and len(waves)==32
    def play(part, reduction, selected=(0,1)):
        saved = []
        switched = 0
        for upd in updates:
            rows=[w for w in waves if w['update']==upd['step']]
            assert len(rows)==4
            times={}
            for gpu in {w['gpu'] for w in rows}:
                a,b=sorted((r for r in rows if r['gpu']==gpu),key=lambda w:w['wave'])
                assert (a['wave'],b['wave'])==(0,1)
                cut=sum(r[part] for r in (a,b) if r['wave'] in selected)*reduction
                times[gpu]=b['finish']-cut
            assert max(w['finish'] for w in rows)==upd['wave_pair']
            saved.append(upd['wave_pair']-max(times.values()))
            switched+=int(max(times,key=times.get)!=upd['slow_gpu'])
        return dict(saved_s=round(mean(saved),3),min_saved_s=round(min(saved),3),
                    max_saved_s=round(max(saved),3),switched=switched,
                    saved_fraction=round(sum(saved)/sum(u['training_wall'] for u in updates),6))
    def threshold(part):
        if play(part,1)['saved_fraction']<.05:
            return None
        lo,hi=0.,1.
        for _ in range(24):
            mid=(lo+hi)/2
            if play(part,mid)['saved_fraction']<.05:
                lo=mid
            else:
                hi=mid
        return round(hi,5)
    first_second = {}
    for part in ('reset','physics','reward','obs','execution'):
        first_second[part]=[round(mean(x[part] for x in waves if x['wave']==i),3) for i in (0,1)]
    return dict(method='counterfactual, other timings and gaps fixed, per-card two waves serial then max',
                eval_reference=dict(wall=mean(de_times),target_5pct_s=round(mean(de_times)*.05,3),
                                    observation_fraction=de_fraction('observation'),reward_fraction=de_fraction('reward')),
                grpo_reference=dict(wall=log['mean_wall_s'],target_5pct_s=round(log['mean_wall_s']*.05,3),
                                    target_fraction={k:threshold(k) for k in ('reset','physics','reward','obs')},
                                    waves_mean_s=first_second),
                score40=play('reward',.4),score60=play('reward',.6),obs100=play('obs',1),
                second_reset_half=play('reset',.5,(1,)),both_reset_quarter=play('reset',.25))


if __name__=='__main__':
    print(json.dumps(calc(Path(sys.argv[1])),indent=2))
