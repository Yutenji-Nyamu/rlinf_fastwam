"""Summarize the actual sorting-system experiments without mixing component and job timings."""
import json,statistics
from pathlib import Path
from size_runtime import B,EVALUATION,OUT
from size_official_cohort import read,save

def summarize():
    root=OUT/'checks/sorting-simulator-layout-v1'
    full=read(B/'public/size-sort-full-replay.json')
    rows=[]
    for case in full['cases']:
        tag=f"g{case['card']}-p{case['lanes']}-s{int(case['scalar'])}"
        lanes=[read(f) for f in (root/tag).glob('lane-*.json')]
        episodes=[r for w in lanes for r in w['episodes']]
        rows.append(dict(tag=tag,**case,action_steps=sum(r['steps'] for r in episodes),
                         median_steps_per_second=statistics.median(r['steps']/r['seconds'] for r in episodes),
                         last_setup_s=max(w['setup_seconds'] for w in lanes)))
    mem=[]
    for f in EVALUATION.glob('*-train-origin192-v1/formal/A/wave-*.json'):
        if 'cabinet' not in f.parents[2].name:mem.append(read(f)['peak_mib'])
    footprint={}
    path=root/'resources.jsonl'
    if path.exists():
        for line in path.read_text().splitlines():
            for tag,v in json.loads(line)['memory'].items():
                if v['initializations']==48:
                    footprint[tag]=max(footprint.get(tag,0),v['pss_gib'])
    out=dict(equal=full['exact'],cases=rows,production_vram_mib=dict(min=min(mem),median=statistics.median(mem),peak=max(mem)),pss_gib=footprint)
    if (B/'public/size-sort-cpu-only-topp.json').is_file():out['cpu_only']=read(B/'public/size-sort-cpu-only-topp.json')
    save(B/'public/size-sort-system-results.json',out)
    print([(r['tag'],round(r['seconds']),round(r['median_steps_per_second'],2)) for r in rows])
if __name__=='__main__':summarize()
