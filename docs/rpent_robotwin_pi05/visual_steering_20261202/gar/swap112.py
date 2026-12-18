"""Replace individual groups of the two-target baseline with three-target interpolation in the real qpos loop. Keep the first command unchanged."""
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
        a,b=compress(commands,2),compress(commands,3)
        for label,cols in [('right_arm',slice(7,13)),('right_jaw',slice(13,14)),
                           ('right_both',slice(7,14)),('jaw_pair', [6,13]),
                           ('arms_pair',[0,1,2,3,4,5,7,8,9,10,11,12])]:
            mix=a.copy()
            mix[:,cols]=b[:,cols]
            result=replay(api,seed,mix)
            result['changed']=label
            observations.append(result)
    return observations

if __name__=='__main__':
    print("AUDIT="+json.dumps(study(Path(sys.argv[1]),json.load(sys.stdin),int(sys.argv[2]),int(sys.argv[3]))))
