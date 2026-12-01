"""Exercise the native-action clock and exception cleanup without opening a GPU."""
from pose_switch import ActionWriteback


class Context:
    def __init__(self):
        self.enabled=True
        self.changed=[]

    def get_physx_update_transformations_settings(self):
        return self.enabled,False,False

    def set_physx_update_transformations_settings(self,*,update_to_usd):
        self.changed.append(update_to_usd)
        self.enabled=update_to_usd


def check(end):
    ctx=Context()
    switch=ActionWriteback(ctx,end)
    steps=[]
    def step():
        steps.append(ctx.enabled)
    # Reset/observation physics stays native. Two actions cover the boundary.
    switch.small_step(step)
    def move():
        for _ in range(10):
            switch.small_step(step)
        switch.check_boundary()
        assert ctx.enabled
    for _ in range(2):
        switch.action(move)
    expected=([False]*9+[True]) if end else [True]*10
    assert steps==[True]+expected*2 and switch.total_steps==20 and switch.actions==2
    assert ctx.changed==([False,True]*2 if end else [])
    def broken():
        switch.small_step(step)
        raise LookupError("test")
    try:
        switch.action(broken)
    except LookupError:
        pass
    assert ctx.enabled and not switch.inside


if __name__=="__main__":
    check(False)
    check(True)
    print("native: 20/20 real steps, 20 publications; action-end: 20/20 real steps, 2 publications; reset and failure restore checked")
