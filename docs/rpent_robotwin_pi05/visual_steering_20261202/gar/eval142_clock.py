"""Build a compact clock reference from the 34 replayed expert demonstrations only."""
import json
from pathlib import Path
import numpy as np


def export(directory, labels):
    spans=json.loads(labels.read_bytes())['events']
    values={}
    with np.load(directory/'track137.npz') as cmds,np.load(directory/'teacher139.npz') as ref:
        for i,k in enumerate(sorted(ref.files,key=int)):
            w=ref[k].astype(float)
            q=cmds['e'+k][:len(w)].astype(float)
            assert w.shape==(len(q),19) and q.shape[1]==14
            values[f'q{i}']=q
            values[f'w{i}']=w
            values[f's{i}']=np.array(json.dumps(spans[int(k)]['spans'],sort_keys=True))
    assert len(values)==34*3
    np.savez_compressed(directory/'eval142clock.npz',**values)


if __name__=='__main__':
    import sys
    export(Path(sys.argv[1]),Path(__file__).with_name('label114.json'))
