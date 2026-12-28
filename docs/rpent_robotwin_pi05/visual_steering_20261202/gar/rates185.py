"""Expected sampling mass using 182's manifest. No new samples are drawn."""
import json,sys
from pathlib import Path
from collections import defaultdict
from statistics import mean

def audit(base):
    pool=json.loads((base/'dense158/manifest159.json').read_bytes())
    by_task=defaultdict(lambda:defaultdict(list))
    for row in pool:
        if row['style']!='follow':continue
        choices=row['starts']
        goal=min(row['goals'])
        lo=max(choices[0],goal-160)
        hi=min(row['focus'][1],choices[-1],goal-1)
        assert lo<=hi
        visible=(hi-lo+1)/len(choices)
        by_task[row['t']][row['group']].append((visible,row.get('stage')))
    results={}
    for task,groups in by_task.items():
        visible=mean(mean(x for x,_ in group) for group in groups.values())
        results[task]={'groups':len(groups),'uniform_in_band':visible}
        for focus in (.50,.60):
            in_band=focus+(1-focus)*visible
            results[task][str(focus)]=dict(in_band=in_band,expected_round=round(200000*32*.2*.2*in_band))
    print(json.dumps(results,sort_keys=True,indent=2))
if __name__=='__main__':audit(Path(sys.argv[1]))
