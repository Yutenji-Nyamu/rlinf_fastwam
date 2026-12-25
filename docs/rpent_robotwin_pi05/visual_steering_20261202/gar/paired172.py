from pathlib import Path
import json,statistics,sys


def paired(path):
    data={}
    for x in json.loads((path/'selected152.json').read_bytes()):
        if x['channel'] not in (5,6,7,8):
            continue
        seq=[json.loads(p.read_bytes()) for p in Path(x['results']).glob('seed-*/result.json')]
        seq={r['seed']:(r['native_success'],r['steps']) for r in seq}
        assert len(seq)==192
        data[x['step'],x['channel']]=seq
    out={}
    for (s,c),target in data.items():
        for key in [(s,5),(93000,c)]:
            base=data[key]
            assert set(base)==set(target)
            both=[t for t in base if base[t][0] and target[t][0]]
            out[f'{key[0]}-{key[1]}_to_{s}-{c}']=dict(
                won=sorted(t for t in base if not base[t][0] and target[t][0]),
                lost=sorted(t for t in base if base[t][0] and not target[t][0]),
                both=len(both),faster=sum(target[t][1]<base[t][1] for t in both),
                median_change=statistics.median(target[t][1]-base[t][1]for t in both))
    return out


if __name__=='__main__':
    print(json.dumps(paired(Path(sys.argv[1]))))
