"""CPU diagnostic, unchanged contacts, same actions except the approach by the six left joints."""
from pathlib import Path
import sys, os, json
import numpy as np
from cabinet_motion73 import replay_plans

def make(root,seed):
    base=np.load(root/f'candidate-{seed}.npz')['recenter-44500']
    start=np.array(json.loads((root/f'motion-{seed}-recenter.json').read_text())['suffix'][0]['real'])
    for index,(bend,clear) in enumerate(((1.55,.27),(1.35,.27),(1.15,.27),(1.35,.18))):
        waypoints=[start,
            [-clear,bend,bend-.05,-1.51,-.02,start[-1]],
            [-.64,bend,bend-.05,-1.46,-.02,start[-1]],
            base[31,:6]]
        action=base.copy()
        for j,values in enumerate(zip(*waypoints)):
            action[:32,j]=np.interp(np.arange(1,33),[0,12,20,32],values)
        assert np.array_equal(action[:,6:],base[:,6:]) and np.array_equal(action[31:],base[31:])
        yield 'out'+str(index),action

if __name__=='__main__':
    root=Path(sys.argv[1]); seed=int(sys.argv[2])
    replay_plans(root,seed,make(root,seed),'retreat74')
    os._exit(0)
