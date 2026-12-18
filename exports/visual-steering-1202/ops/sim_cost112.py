"""Separate the display's first draw from the same-seed workers' reset captures."""
import json
from pathlib import Path
from statistics import mean
import sys


def read(p):
    return json.loads(p.read_bytes())


def breakdown(root):
    output={}
    for route in ('TE','TG'):
        rows=[]
        for slug in ('profile58/'+route+'/setup','accel59/width/'+route+'/*/setup','accel60/'+route+'/repeat/*/case'):
            for f in sorted(root.glob(slug+'/build.jsonl')):
                group = [json.loads(r)['elapsed'] for r in f.read_text().splitlines()]
                if not all('head_first' in r for r in group):
                    continue
                fields=['get_obs','left_first','right_first','head_first']
                t={k:sum(x[k] for x in group) for k in fields}
                rows.append(dict(source=str(f.relative_to(root)),n=len(group),seconds=t))
        output[route]=dict(old_individual_cameras=rows)
    tg=root/'accel79/tg94-resident-1797499377256655402'
    costs=[json.loads(l) for l in (tg/'initial-cost.jsonl').read_text().splitlines()]
    assert len(costs)==24*16
    setup=[]
    for wave in range(2):
        for i in range(12):
            case=tg/f'resident/{i}/{(i+wave)%4}/case'
            p=[json.loads(l) for l in (case/'build.jsonl').read_text().splitlines()]
            assert len(p)==8
            setup.append(read(case/'clock.json')['setup'])
    misses=[r['s'] for r in costs if not r['hit']]
    assert len(misses)==len(setup)==24
    output['TG']['shared']=dict(groups=len(setup),setup_total=sum(setup),miss_total=sum(misses),
                              all_initial_queries_total=sum(r['s'] for r in costs),miss_max=max(misses))
    for route in ('DE','DG'):
        workers=[read(p) for p in sorted(root.glob('accel60/'+route+'/repeat/*/case/worker/measurement.json'))]
        assert len(workers)==(2 if route=='DE' else 4)
        assert all(r['steps']==50 for r in workers)
        output[route]=dict(workers=len(workers),reset_mean=mean(r['reset_s'] for r in workers),
                           reset_render_mean=mean(r['reset_nested']['static']['seconds'] for r in workers),
                           step_mean=mean(r['step_s'] for r in workers),
                           step_render_mean=mean(r['operations']['render'] for r in workers))
    return output


if __name__=='__main__':
    print(json.dumps(breakdown(Path(sys.argv[1]))))
