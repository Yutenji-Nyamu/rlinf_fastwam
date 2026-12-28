"""Suggest a nested Ora pilot split without training or collecting new trajectories."""
from pathlib import Path
import json
import sys
from collections import Counter


def describe(task_dir, replay):
    bank = json.loads((task_dir/'bank.json').read_bytes())
    train = json.loads((task_dir/'training.json').read_bytes())
    assert bank['sha256'] == '04b6953956d718cbc7c6c6b147bfa02be246da4bc11c9083ea374fa03f6fad8f'
    shared = {x['seed']: x for x in train if str(x['seed']) in bank['by_seed']}
    assert len(shared) == 34 and len(train) == 50
    objects = Counter()
    proposed = [0,8,46,53,97,340,61,70,108,199]
    entries = []
    for seed, row in shared.items():
        matched = bank['by_seed'][str(seed)]
        old, new = row['params']['{A}'], matched['episode_info']['{A}']
        assert old.split('/')[0] == new.split('/')[0]
        objects[old == new] += 1
        if seed not in proposed:
            continue
        item = dict(seed=seed, training_episode_by_seed=row['episode'],
                    sentence_from_episode=matched['training_episode'],
                    training_asset=old, bank_asset=new, initial_xy_m=[
                        [round(v,4) for v in xyz[:2]] for xyz in matched['initial_xyz']])
        ref = replay/(str(seed)+'-reference.json')
        if ref.exists():
            d=json.loads(ref.read_bytes())
            assert d['role']=='expert_diagnostic' and d['seed']==seed
            item['stable_reference']=bool(d['success'] and d['stable'])
        entries.append(item)
    assert len(entries)==len(proposed)
    entries.sort(key=lambda x: proposed.index(x['seed']))
    return dict(scope='Proposal only. No model scores. First five form a subset of ten. Missing reference means unverified.',
                same_category=len(shared), same_asset=objects[True], different_asset=objects[False],
                candidates=entries)


if __name__ == '__main__':
    print(json.dumps(describe(Path(sys.argv[1]),Path(sys.argv[2])), indent=2))
