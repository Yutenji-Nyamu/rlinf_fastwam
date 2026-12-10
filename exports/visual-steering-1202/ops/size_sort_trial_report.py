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
def apply_sorting_choice():
    """Enable measured sorting variants and preserve independent queue settings."""
    report=read(B/'public/size-sort-system-results.json')
    cases={(r['lanes'],r['scalar']):r for r in report['cases']}
    if not report['equal'] or any(r['n']!=48 or r['mismatches'] for r in cases.values()):
        raise ValueError('Native sorting comparison is incomplete')
    signatures={case['signature'] for case in cases.values()}
    if len(signatures)!=1:raise ValueError('Sorting success source changed')
    scalar=all(cases[n,True]['seconds']<cases[n,False]['seconds']*.98 for n in (4,6))
    cpu=report.get('cpu_only',{})
    stats=cpu.get('planner_stats',{})
    verified=(len(cpu.get('seeds',()))==12 and not cpu['mismatches'] and stats.get('fallbacks')==0
              and stats.get('calls',0)>1000 and stats.get('cpu_workers')==3)
    use_cpu=(verified and cpu['candidate']['seconds']<.97*cpu['control']['seconds']
             and cpu['candidate']['peak_mib']<=cpu['control']['peak_mib']+512)
    state=B/'size-ranking-1207/sorting-execution-choice.json'
    choice=read(state) if state.exists() else {}
    choice.update(task='blocks_ranking_size',lanes=4,scalar=scalar,score_source=signatures.pop(),
                  report='size-sort-full-replay.json',cpu_planners=3 if use_cpu else 0,cpu_report='size-sort-cpu-only-topp.json')
    save(state,choice)
    print('sorting',choice['cpu_planners'],choice['scalar'])

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    summarize()
    if args.apply:apply_sorting_choice()
