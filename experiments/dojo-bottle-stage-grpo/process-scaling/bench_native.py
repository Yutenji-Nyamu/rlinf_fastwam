"""Run the real scaling comparison in the original simulator's isolated device view."""
import json
import os
from pathlib import Path
import runpy
import sys
from scaling_trial import ROOT, before, replay

if __name__=="__main__":
    if os.environ.get("DOJO_SCALING_CHILD"):
        native=Path(os.environ["DOJO_BENCH_NATIVE_ENTRY"])
        sys.path.insert(0,str(native.parent))
        import dojo_reset_pair
        dojo_reset_pair.maybe_run=lambda *_:None
        dojo_reset_pair.run_in_shadow=replay
        runpy.run_path(str(native),run_name="__main__")
    else:
        selected = sys.argv[1:2] == ["--selected"]
        if selected:
            sys.argv.pop(1)
        native=Path(sys.argv[1]).resolve(strict=True)
        os.environ["DOJO_BENCH_NATIVE_ENTRY"]=str(native)
        sys.argv=[sys.argv[0],*sys.argv[2:]]
        cfg=json.loads(Path(os.environ["DOJO_GRPO_NATIVE_CONFIG"]).read_text())
        ROOT.mkdir(exist_ok=True)
        if selected:
            from selected_policy import start
            start(cfg,Path(__file__).resolve())
        else:
            (ROOT/"armed").touch()
            (ROOT/"policy-enabled").touch()
            before(cfg,Path(__file__).resolve())
