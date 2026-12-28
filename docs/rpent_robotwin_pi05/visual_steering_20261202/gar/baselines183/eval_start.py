"""Check for byte-identical observations and starts before proposing reuse."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np


def profile(root):
    groups = defaultdict(list)
    time_by_seed = defaultdict(list)
    versions = defaultdict(set)
    n = carried = replay = steps = calls = 0
    for path in sorted((root/'scores').rglob('result.json')):
        row = json.loads(path.read_text())
        seed = row['seed']
        with np.load(path.parent/'tape.npz') as z:
            signature = []
            for name in ('images','states','intrinsic','extrinsic','commands'):
                signature.append(sha256(z[name][0].tobytes()).digest())
        signature.append((str(row['checkpoint']), row['channel']))
        groups[seed].append(signature)
        versions[seed].add((str(row['checkpoint']), row['channel']))
        time_by_seed[seed].append((row['complete'],row['pixels_s']))
        carried += row['carried']['accepted']
        replay += row['carried']['replayed']
        n += 1
        steps += row['steps']
        calls += len(row['calls'])
    assert n == 288 and len(groups) == 48 and all(len(v) == 6 for v in groups.values())
    def count(ids):
        counts = [len(set(tuple(row[i] for i in ids) for row in v)) for v in groups.values()]
        return dict(distinct=sum(counts), seeds_all_same=counts.count(1))
    pixels = [t for v in time_by_seed.values() for _,t in sorted(v)[1:]]
    return dict(trials=n, calls=calls, executed=steps, accepted=carried, replayed=replay,
                same_start_rgb=count([0]), same_start_state=count([1]),
                same_full_start=count([0,1,2,3]), same_first_command=count([4]),
                command_plus_variant=count([4,5]), variants_per_seed=sorted({len(v) for v in versions.values()}),
                pixels_later_5_s=round(sum(pixels),3),
                pixels_all_s=round(sum(t for v in time_by_seed.values() for _, t in v),3))


if __name__ == '__main__':
    print(json.dumps(profile(Path(sys.argv[1])), indent=2))
