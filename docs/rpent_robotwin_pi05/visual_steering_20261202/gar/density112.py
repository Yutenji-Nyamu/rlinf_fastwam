"""Execute equal-budget interpolation in the real qpos loop. Keep the first command unchanged."""
import json,sys
from pathlib import Path
import numpy as np
from demo_playback import compress,replay

def study(z, cases, part, workers):
    path=z.parents[1]/"ops/cabinet_cpu_replay.py"
    api=dict(__name__="__main__",__file__=str(path))
    exec(compile(path.read_text().split('if __name__=="__main__":')[0],str(path),"exec"),api)
    api["enable"]()
    observations=[]
    for seed,commands in cases[part::workers]:
        for n in (50,1,2,3,5,8,12,16):
            result=replay(api,seed,np.asarray(commands) if n==50 else compress(commands,n))
            result['budget']=n
            observations.append(result)
    return observations

if __name__=='__main__':
    print("AUDIT="+json.dumps(study(Path(sys.argv[1]),json.load(sys.stdin),int(sys.argv[2]),int(sys.argv[3]))))
