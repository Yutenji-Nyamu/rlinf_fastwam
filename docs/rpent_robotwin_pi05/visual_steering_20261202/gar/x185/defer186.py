"""Opt-in X186 EE test, process local. Leave the single solver and every reset intact.
Call install(planner_module) only inside an isolated robotwin evaluation client before making the task.
"""
from collections import Counter

def install(planner):
    if getattr(planner.MotionGen, '_x186_batch_probe', False):
        return planner.MotionGen.counters
    ctor = planner.MotionGen
    counters = Counter()
    class Deferred:
        _x186_batch_probe = True
        def __init__(self, *a, **kw):
            self.impl = ctor(*a, **kw)
            self.batch = None
        def warmup(self, *a, **kw):
            # Only Robotwin's unused expert-grasp planner. Keep the real single solver warm.
            if not a and list(kw)==['batch'] and kw['batch']>1 and self.batch is None:
                self.batch = kw.copy()
                counters['deferred'] += 1
                return
            self._flush()
            counters['standard'] += 1
            return self.impl.warmup(*a, **kw)
        def _flush(self):
            if self.batch is not None:
                self.impl.warmup(**self.batch)
                self.batch = None
                counters['materialized'] += 1
        def __getattr__(self, name):
            self._flush()
            return getattr(self.impl, name)
    Deferred.counters = counters
    planner.MotionGen = Deferred
    return counters
