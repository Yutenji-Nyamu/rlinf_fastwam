"""Expert order ablation. Only change when the left lift starts, in this CPU process."""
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
    exec(compile(src.replace(old, "before=64"), "expert_order", "exec"), vars(chain109))
    os.environ['KEEP_CLEAR'] = '1'
    run(Path(z), json.load(sys.stdin), int(part), int(count), list(range(192)), 3, [2])
    sys.stdout.flush()
    os._exit(0)
