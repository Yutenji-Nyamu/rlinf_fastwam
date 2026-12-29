"""Check if memoizing raw commands could explain native throughput."""
from pathlib import Path
import json
import numpy as np


def count(root):
    output = []
    for t in range(5):
        files = sorted((root / str(t) / '5').glob('*/tape.npz'))
        assert len(files) == 48
        counts = dict(t=t, scenes=len(files), arm_requests=0, equal_goal=0, equal_goal_start=0,
                      rounded_goal_start=0, repeated_adjacent_goal=0)
        for file in files:
            with np.load(file) as data:
                controls = data['commands']
                states = data['states']
            n = len(controls)
            assert states.shape == (n+1, 40) and controls.shape[1] == 16
            for k in [0, 1]:
                goal = controls[:, 8*k:8*k+7]
                q = states[:-1, 14+6*k:20+6*k]
                counts['arm_requests'] += n
                counts['equal_goal'] += n - len(np.unique(goal, axis=0))
                counts['repeated_adjacent_goal'] += int((goal[1:] == goal[:-1]).all(1).sum())
                for key, start in [('equal_goal_start', q), ('rounded_goal_start', np.round(q, 5))]:
                    counts[key] += n - len(np.unique(np.c_[goal, start], axis=0))
        output.append(counts)
    return output


if __name__ == "__main__":
    print(json.dumps(count(Path(__file__).resolve().parents[2] / 'handoff182/native186/scores')))
