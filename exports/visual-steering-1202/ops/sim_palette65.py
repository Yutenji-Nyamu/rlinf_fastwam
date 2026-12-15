"""Audit the archived display colour against the USDZ material, on CPU.
Only UV coverage and summary statistics are exported to the report.
Run with the native USD python environment and a local copy of sim_usdz.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from sim_usdz import export


def main(repo, root):
    assets = {}
    reports = []
    for layout in (0, 2, 3, 6, 1, 4, 5, 7):
        capture = root / f"recheck65/{1+layout//4}/case/worker/layout{4+layout%4}"
        links = json.loads((capture / 'links.json').read_bytes())['links']
        parts = [(i, int(name.split('/')[-1].split('_')[1]))
                 for i, name in enumerate(links) if '/rigid/bottle/' in name]
        assert len(parts) == 4
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            dest = Path(tmp)
            if any(key not in assets for _, key in parts):
                export(repo, dest, capture)
                for spec in json.loads((dest/'textures.json').read_bytes()):
                    i, key = spec['index'], spec['asset']
                    with np.load(dest/f'uv{i}.npz') as uv:
                        n = len(uv['index'])
                        valid = (uv['layer'] >= 0) & np.isfinite(uv['uv']).all(-1)
                        assets[key] = dict(textures=len(spec['files']), triangles=spec['triangles'],
                                           corners=n, textured=int(valid.sum()))
        with np.load(capture/'meshes.npz') as mesh:
            for i, key in parts:
                raw = mesh[f'c{i}']
                assert len(mesh[f'f{i}']) == assets[key]['triangles']
                reports.append(dict(layout=layout, asset=key, constant=bool((raw[0]==raw).all()),
                                    rgb=np.rint(raw[0]*255).astype(int).tolist()))
    (root/'material-audit.json').write_text(json.dumps(dict(assets=assets, reports=reports)))
    print('unique',len(assets),'instances',len(reports),'flat',sum(r['constant'] for r in reports))
    for key, row in assets.items():
        print(key, row['textures'], round(row['textured']/row['corners'],4))


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
