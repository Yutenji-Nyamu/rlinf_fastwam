"""Record warmed 96-scene wave time and matched scene workloads for adjacent sorting checkpoints."""
from size_runtime import B, EVALUATION
from size_official_cohort import read, save

def measurements(checkpoint):
    folder=EVALUATION/f'prompt-task-8-step-{checkpoint}-train-origin192-v1'/'formal/A'
    waves={}
    for card in (5,6):
        waves[card]=[read(f) for f in sorted(folder.glob(f'wave-*-g{card}.json'))]
    rows=[]
    for pair in zip(waves[5],waves[6]):
        seeds=sorted(seed for wave in pair for seed in wave['completed'])
        if len(seeds)!=96 or len(set(seeds))!=96:continue
        episodes=[read(folder/f'seed-{seed}/result.json') for seed in seeds]
        seconds=max(w['seconds'] for w in pair)
        rows.append(dict(seeds=seeds,seconds=seconds,actions=sum(e['steps'] for e in episodes),
                         successes=sum(e['native_success'] for e in episodes),peak_mib=max(w['peak_mib'] for w in pair),
                         invalid=sum(len(w['invalid']) for w in pair)))
    records=[read(f) for f in folder.glob('cpu-planner-*.json')]
    return dict(waves=rows,cpu_native_calls=sum(r['calls'] for r in records),cpu_fallbacks=sum(r['fallbacks'] for r in records))
if __name__=='__main__':
    reports={str(step):measurements(step) for step in (30000,27200,27000)}
    if reports['27000']['waves']:
        for data in reports.values():
            for old,new in zip(data['waves'],reports['27000']['waves']):
                if old['seeds']!=new['seeds']:raise ValueError('Wave scene assignment differs')
    save(B/'public/size-sort-live-evaluation.json',reports)
    for step,data in reports.items():
        print(step,[(round(r['seconds'],1),r['actions'],r['successes']) for r in data['waves']],data['cpu_native_calls'],data['cpu_fallbacks'])
