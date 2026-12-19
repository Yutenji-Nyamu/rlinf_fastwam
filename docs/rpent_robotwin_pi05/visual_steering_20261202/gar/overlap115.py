"""Overlap lift and pull. Keep both pose sequences, the controller, and the original horizon."""
import inspect
import json
import os
from pathlib import Path
import sys
import chain109
from carry114 import run

if __name__ == '__main__':
    z, part, count = sys.argv[1:4]
    src = inspect.getsource(chain109.episode)
    old = "before=64 if legacy else 88 if variant in ('lift','settle') else 0"
    assert src.count(old) == 1
    src = src.replace(old, "before=64")
    right = "for r in right:"
    late = "for i,a in enumerate(left[before:],before):"
    assert src.count(right)==src.count(late)==1
    src = src.replace(right,"""for j,r in enumerate(right,1):
            if j>=99:cmd[:7]=left[64+min(j-99,23)][:7]""")
    # Keep the same prefix length so the placement phase still begins after 227 actions.
    src = src[:src.index(late)] + """for _ in range(24):
            task.take_action(cmd.copy(),action_type="qpos")
""" + src[src.index("        def now():"):]
    exec(compile(src, "overlap", "exec"), vars(chain109))
    os.environ['KEEP_CLEAR'] = '1'
    run(Path(z), json.load(sys.stdin), int(part), int(count), list(range(192)), 3, [2])
    sys.stdout.flush()
    os._exit(0)
