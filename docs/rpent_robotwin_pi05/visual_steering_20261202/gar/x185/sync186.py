"""Read-only X186 B256 proposal. No model launch, scheduler changes or writes to 185."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import math

import numpy as np

X = Path(__file__).resolve().parent
GAR = X.parent
BATCH, UPDATES, SAVE = 256, 31_250, 250
RANK_BATCH = BATCH // 2
MICROS = (128, 64, 32)
BRANCH_MAP = [0]*9 + [2] + [1]*9 + [3]
DRAW = 'b922f68a66bcf441cc50183b16550058e73767cab562b8e9c93e610fa20403a8'
MANIFEST = '9e7a1de2c4ad3acc836471f34d97261e6de5d92dd520a5e6af98d9bd05dd1a45'


def read(path):
    return json.loads(path.read_bytes())


def rates(index):
    """Zero-based optimizer update. Preserve X185's two 128,000-window stages."""
    if not 0 <= index < UPDATES:
        raise ValueError(index)
    if index < 500:
        return 0., 1e-5, 1e-4
    scale = ((index+1-500)/500 if index < 1000 else
             .55 + .45*math.cos(math.pi*(index+1-1000)/(UPDATES-1000)))
    return 1e-4*scale, 1e-5*scale, 1e-4*scale


def aux_weights(index):
    """Starting candidates only. The X185 core LR stays at zero during the first stage."""
    if not 0 <= index < UPDATES:
        raise ValueError(index)
    k = max(0, index + 1 - 500)
    return dict(spatial=.30*min(1., k/250), relative_tcp=.015*min(1., k/500))


def rank_draws(draws, index, rank):
    """Preserve the pi185 DistributedSampler rank and the 16-row RNG boundaries."""
    if rank not in (0, 1) or not 0 <= index < UPDATES:
        raise ValueError((index,rank))
    a = index * BATCH
    return draws[a:a+BATCH].reshape(-1, 16, 2)[:, :, rank]


def guide_mask(guide, catalog, lengths, groups, index, rank, seed):
    parts = []
    for j, ids in enumerate(groups):
        valid = np.arange(160)[None, :] < lengths[ids, None]
        rng = np.random.default_rng([182, seed, rank, index*8+j])
        keys = guide.choose(rng, catalog[ids], valid)
        parts.append(keys[..., BRANCH_MAP])
    return np.concatenate(parts, axis=0)


def check_pool(root, guide, seed):
    """Optional check against the actual joint185 tree. Inputs are opened read-only."""
    dense = root/'dense158/manifest159.json'
    if hashlib.sha256(dense.read_bytes()).hexdigest() != MANIFEST:
        raise ValueError('Unexpected five-task manifest')
    draws = np.load(root/'draws64.npy', mmap_mode='r').reshape(-1)
    if (len(draws) != BATCH*UPDATES or draws.dtype != np.dtype('<i4') or
            hashlib.sha256(draws).hexdigest() != DRAW):
        raise ValueError('Unexpected pi185 draw stream')
    catalog, lengths = [np.load(root/f, mmap_mode='r') for f in ('catalog.npy', 'lengths.npy')]
    if draws.min() < 0 or draws.max() >= len(catalog) or np.any(lengths[draws] <= 0):
        raise ValueError('Invalid training rows')
    n = 0
    for step in (0, 249, 499, 500, 999, 1000, 30000, UPDATES-1):
        for rank in (0, 1):
            groups = rank_draws(draws, step, rank)
            compare(guide, catalog, lengths, groups, step, rank, seed)
            n += groups.size
    return dict(windows=len(draws), checked_masks=n, real_inputs=True)


def compare(guide, catalog, lengths, groups, index, rank, seed):
    if groups.shape != (8, 16):
        raise ValueError(groups.shape)
    actual = guide_mask(guide, catalog, lengths, groups, index, rank, seed)
    pi = np.concatenate([guide.targets((catalog,lengths), ids, seed, rank, index*8+j)
                         for j, ids in enumerate(groups)])
    np.testing.assert_array_equal(actual, pi[..., guide.COLUMNS][..., BRANCH_MAP])
    assert not actual[np.arange(160)[None, :] >= lengths[groups.ravel(), None]].any()


def audit(guide, seed):
    audit = read(GAR/'pi185/receipts.json')['joint185']
    ref = read(GAR/'pi185/admit-full.json')
    assert audit['draw_sha256'] == ref['draw_sha256'] == DRAW
    assert audit['new_manifest'] == MANIFEST
    assert ref['windows'] == BATCH * UPDATES == ref['steps']*ref['batch']
    assert audit['new_samples'] == ref['added_draws']
    assert audit['episodes'] == 2799 and audit['physical_starts'] == 617684
    assert BATCH*SAVE == 128*500 and UPDATES % SAVE == 0
    assert all(m*2*(RANK_BATCH//m)==BATCH for m in MICROS)
    assert rates(499)[0] == 0 and rates(500)[0] > 0
    np.testing.assert_allclose(rates(999), (1e-4,1e-5,1e-4))
    np.testing.assert_allclose(rates(UPDATES-1), (1e-5,1e-6,1e-5))
    assert aux_weights(499) == dict(spatial=0., relative_tcp=0.)
    assert aux_weights(749) == dict(spatial=.30, relative_tcp=.0075)
    assert aux_weights(999) == dict(spatial=.30, relative_tcp=.015)
    draws = np.arange(BATCH*UPDATES, dtype=np.int32)
    # Use a separate synthetic sequence for the mask test. No remote IDs here.
    rng = np.random.default_rng(186)
    lengths = rng.integers(1,161,size=BATCH)
    catalog = rng.integers(0,2,size=(BATCH,160,4),dtype=np.uint8)
    catalog[np.arange(BATCH), lengths-1, np.arange(BATCH)%4] = 2
    cases = (0,249,499,500,999,1000,30000,UPDATES-1)
    for i in cases:
        parts = []
        for r in (0,1):
            groups = rank_draws(draws, i, r)
            compare(guide, catalog, lengths, groups%BATCH, i, r, seed)
            parts.append(groups)
        np.testing.assert_array_equal(np.stack(parts, -1).reshape(-1), draws[i*BATCH:(i+1)*BATCH])
    speed = {x['batch']:x for x in read(X/'throughput.json')['measured']['cases']
             if x['method']=='prefetch'}
    a,b = (speed[k]['windows_s'] for k in (128,256))
    return dict(stage='proposal_only', batch=BATCH, updates=UPDATES, save_every=SAVE,
                accumulation_by_rank_micro={str(m):RANK_BATCH//m for m in MICROS},
                proposal_at_update={str(i):dict(rates=rates(i-1), **aux_weights(i-1))
                                    for i in (500, 750, 1000, UPDATES)},
                windows=ref['windows'], old_X_budget_steps=7_680_000//BATCH,
                receipts=dict(pool_size=audit['episodes'], starts=audit['physical_starts'],
                    draw_sha256=DRAW, new_samples=audit['new_samples'], follow=audit['follow'],
                    branch=audit['actual_branch'], distinct_ids=audit['distinct']),
                estimated_context_GiB=round(audit['distinct']*200*1024*2/2**30,3),
                previous_short_test=dict(throughput_gain_pct=round(100*(b/a-1),3),
                    seconds_saved_at_7680000=round(7_680_000*(1/a-1/b),2)),
                synthetic_windows=BATCH*len(cases), mask_seed=seed, real_inputs=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pool', type=Path)
    p.add_argument('--seed', type=int, default=1000)
    args = p.parse_args()
    spec = importlib.util.spec_from_file_location('guide182', GAR/'guide182.py')
    guide = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guide)
    result = audit(guide, args.seed)
    if args.pool is not None:
        result.update(check_pool(args.pool, guide, args.seed))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
