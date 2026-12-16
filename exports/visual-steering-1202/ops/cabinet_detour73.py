"""Offline left-arm approach intervention. Keep both jaws and right arm untouched."""
from pathlib import Path
import sys
from cabinet_motion73 import replay_plans
import numpy as np

def variants(root,seed):
    plans = dict(np.load(root/f'candidate-{seed}.npz'))
    baseline=plans['recenter-44500']
    for donor,n in ((1805,22),(1471,22),(1805,34),(1471,34),(1805,50),(1471,50)):
        label=f'left-{donor}-{n}'
        action=baseline.copy()
        with np.load(root/f'candidate-{donor}.npz')as other:
            action[:n,:6]=other['recenter-44500'][:n,:6]
        assert np.array_equal(action[:,6:],baseline[:,6:])
        yield label,action


if __name__=='__main__':
    root,seed=Path(sys.argv[1]),int(sys.argv[2])
    replay_plans(root,seed,variants(root,seed),'detour')
