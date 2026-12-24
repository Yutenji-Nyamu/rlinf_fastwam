"""Read response159 outputs and score physical intermediate targets separately.
Run with the review146 directory and a *-follow.json file from response159.
The matched NPZ contains model outputs. CPU only. No teacher hints at scoring.
"""
import sys
import json
import numpy as np
from pathlib import Path
from collections import defaultdict


def main(m, report):
    sys.path.insert(0, str(m))
    import response159 as ref
    meta = json.loads(report.read_bytes())
    trained = defaultdict(set)
    for r in ref.read(ref.D/'manifest159.json'):
        if r['style'] == 'follow':
            trained[r['group']].add(float(r['branch']))
    rows = []
    recorded = {r['name']: r for r in meta['rows']}
    with np.load(report.with_suffix('.npz')) as model:
        for name, info, j, arm, rgb, state, paths in ref.cases():
            pred = {k: model[name+'-'+str(k)][j, arm].astype(float) for k in paths}
            y = {k: path[j, arm].astype(float) for k, path in paths.items()}
            assert set(y).intersection(trained[name]) == trained[name]
            held = sorted(set(y) - trained[name])
            assert set(held) <= {0.25, 0.75}
            d = y[1] - y[0]
            assert np.linalg.norm(d) > 0
            proj = lambda v: float(v @ d / (d @ d))
            z = {k: proj(pred[k] - pred[0]) for k in pred}
            assert abs(recorded[name]['gain'] - z[1]) < 1e-4
            order = sorted(y, key=lambda k: proj(y[k]-y[0]))
            grouped = dict(group=name, stage=info['stage'], targets=len(pred), slot=j+1,
                ordered=bool(np.all(np.diff([z[k] for k in order])>0)),
                anchors=info['focus'][1]-info['focus'][0]+1,
                gap_degrees=float(np.rad2deg(abs(d).max())), gain=z[1],
                unseen=[dict(level=k, desired=proj(y[k]-y[0]), received=z[k],
                             rmse_deg=float(np.rad2deg(np.mean((pred[k]-y[k])**2)**.5)))
                        for k in held])
            if name in ('104-grasp','281-carry','340-carry'):
                col=int(np.argmax(abs(d)))
                grouped['example']=[[float(k),round(float(np.rad2deg(y[k][col])),3),
                                    round(float(np.rad2deg(pred[k][col])),3)] for k in order]
            if len(held)==2:
                a,b=held
                grouped['middle_gain']=ref.projection(pred[b]-pred[a], y[b]-y[a])
            rows.append(grouped)
    assert len(rows)==93 and sum(len(r['unseen']) for r in rows)==172
    summary={}
    for label in ['all','grasp','handle','carry','place','retreat']:
        r=[v for v in rows if label in ('all',v['stage'])]
        holds=[v for g in r for v in g['unseen']]
        mid=[g['middle_gain'] for g in r if 'middle_gain' in g]
        med=lambda a: round(float(np.median(a)),5) if a else None
        summary[label]=dict(groups=len(r), probes=sum(v['targets'] for v in r),
            slot=med([v['slot']for v in r]), same_state_starts=med([v['anchors']for v in r]),
            end_gain=med([v['gain']for v in r]), ordered=sum(v['ordered']for v in r),
            gap_deg=med([v['gap_degrees']for v in r]), held=len(holds),
            held_rmse_deg=med([v['rmse_deg']for v in holds]), paired=len(mid),
            inner_gain=med(mid), positive=sum(g>0 for g in mid))
        paired = [v for v in r if 'middle_gain' in v]
        summary[label].update(paired_end_gain=med([v['gain'] for v in paired]),
                              above_one=sum(v['middle_gain']>1 for v in paired))
    examples={r['group']:r['example'] for r in rows if 'example' in r}
    out=dict(examples=examples,model=meta['model'],step=meta['step'],summary=summary)
    print('INTERVAL171',json.dumps(out, separators=(',',':'), allow_nan=False))


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
