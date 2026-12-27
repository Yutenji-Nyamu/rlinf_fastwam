"""CPU sidecar for action reconstruction diagnostics only. Does not load a policy."""
import json,sys
import numpy as np
from pathlib import Path
from oracodec import OraCodec,recover,relative
if __name__=='__main__':
    codec=OraCodec(Path(sys.argv[1]))
    for line in sys.stdin:
        d=json.loads(line)
        anchor=np.asarray(d['anchor'])[None,None]
        if 'targets' in d:ids=codec.encode(relative(anchor,np.asarray(d['targets'])[None]))
        else:ids=np.asarray(d['ids'],dtype=int).reshape(1,5)
        decoded=recover(anchor,codec.decode(ids))[0]
        print('ANS183 '+json.dumps(dict(ids=ids[0].tolist(),decoded=decoded.tolist())),flush=True)
