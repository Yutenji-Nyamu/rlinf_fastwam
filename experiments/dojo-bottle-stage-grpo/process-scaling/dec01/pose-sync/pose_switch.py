"""Scope the native position writeback switch to one 10-substep robot action."""
from time import perf_counter


class ActionWriteback:
    def __init__(self, context, end_only):
        self.context = context
        self.end_only = end_only
        self.inside = False
        self.count = 0
        self.actions = 0
        self.total_steps = 0
        self.writes_enabled_at_fetch = 0
        self.physics_s = 0.0
        self.baseline_flags = None
        self.tagged_flags = {}

    def action(self, original, *args, **kwargs):
        if self.inside:
            raise ValueError("Nested robot action")
        if self.baseline_flags is None:
            self.baseline_flags = self.context.get_physx_update_transformations_settings()
            if self.baseline_flags[:2] != (True, False):
                raise ValueError(f"Expected formal position-on, velocity-off settings: {self.baseline_flags}")
        self.count = 0
        self.inside = True
        try:
            result = original(*args, **kwargs)
            self.check_boundary()
            self.actions += 1
            return result
        finally:
            if self.end_only and 0 < self.count < 10:
                self.context.set_physx_update_transformations_settings(update_to_usd=True)
            self.inside = False

    def small_step(self, original, *args, **kwargs):
        if not self.inside:
            return original(*args, **kwargs)
        self.count += 1
        self.total_steps += 1
        if self.count > 10:
            raise RuntimeError("Native controller issued over 10 physics steps per action")
        publish = not self.end_only or self.count == 10
        start = perf_counter()
        if self.end_only and self.count in (1, 10):
            self.context.set_physx_update_transformations_settings(update_to_usd=publish)
        if self.actions == 0 and self.count in (1, 9, 10):
            flags = self.context.get_physx_update_transformations_settings()
            if flags[0] != publish or flags[1:] != self.baseline_flags[1:]:
                raise RuntimeError(f"Native writeback flags differ at substep {self.count}: {flags}")
            self.tagged_flags[self.count] = flags
        self.writes_enabled_at_fetch += int(publish)
        result = original(*args, **kwargs)
        self.physics_s += perf_counter() - start
        return result

    def check_boundary(self):
        if self.count != 10:
            raise ValueError(f"Expected 10 real physics steps before scoring, got {self.count}")
