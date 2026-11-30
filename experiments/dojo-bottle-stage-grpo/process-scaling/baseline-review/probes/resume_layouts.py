"""Resume the original layout RNG at a completed learner-round boundary."""
def advance_layout_rng(rng, completed_rounds, waves_per_round, groups_per_worker, pool_size):
    # Each completed wave requests one vector of group IDs. Eval uses its own fixed reader.
    for _ in range(completed_rounds * waves_per_round):
        rng.randint(0, pool_size, size=groups_per_worker)
