"""Print original images, unmodified, for a local-only browser comparison."""
import base64
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from sim_live79 import EVALUATION, BANK, ROOT


def encode(rgb):
    ok, z = cv2.imencode('.png', np.ascontiguousarray(rgb[:,:,::-1]))
    assert ok
    return base64.b64encode(z).decode('ascii')


def serve(dst):
    out = {}
    data = json.loads((ROOT/'rt99/physics.json').read_bytes())['cases']
    for row in data:
        s = row['seed']
        for label, tag in [('old','route-only-44500'),('new','final-25000')]:
            tape = EVALUATION/('cabinet-placement75-'+tag+BANK)/'formal/A'/f'seed-{s}'
            marks = sorted(int(p.stem.split('-')[1]) for p in tape.glob('input-*.npz'))
            steps = sorted({row['hits'][-2], row['hits'][-1], marks[-1], *[t for t in marks if t>row['hits'][-1]][:1]})
            out[f'{s}-{label}'] = []
            for j in steps:
                with np.load(tape/f'input-{j:04d}.npz') as z:
                    out[f'{s}-{label}'].append(dict(t=j, imgs=[encode(z['head']),encode(z['wrists'][0])]))
    dst.write_text(json.dumps(out))


if __name__ == '__main__':
    serve(Path(sys.argv[1]))
