"""Reuse the bottle-in-bin predicate within one native RewardManager.step call."""


def cached_reward_step(manager):
    original_step = manager.step

    def step(*args, **kwargs):
        parser = manager.func_parser
        native_predicate = parser.is_A_on_B_bottom
        answers = {}

        def bottle_in_bin(query):
            key = (query["env_idx"], query["label_A"], query["label_B"],
                   query["min_z_gap"], query["max_z_gap"])
            if key not in answers:
                answers[key] = native_predicate(query)
            return answers[key]

        parser.is_A_on_B_bottom = bottle_in_bin
        try:
            return original_step(*args, **kwargs)
        finally:
            parser.is_A_on_B_bottom = native_predicate

    return step


def set_train_step_cache(manager, enabled):
    """Install once per manager, allowing reused environments to switch to evaluation."""
    if not hasattr(manager, "_dojo_reuse_bottle_step"):
        if not enabled:
            return False
        original = manager.step
        cached = cached_reward_step(manager)

        def step(*args, **kwargs):
            selected = cached if manager._dojo_reuse_bottle_step else original
            return selected(*args, **kwargs)

        manager.step = step
    manager._dojo_reuse_bottle_step = enabled
    return enabled
