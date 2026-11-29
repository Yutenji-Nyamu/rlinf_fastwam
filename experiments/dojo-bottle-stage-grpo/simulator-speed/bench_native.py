"""Standalone entry point for the fixed-action and closed-policy Dojo comparisons."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys

from trial import ROOT, before_native, replay


def main():
    # Child simulators receive the same Kit arguments and restricted GPU view as their parent.
    if os.environ.get("DOJO_PERF_REPLAY_CHILD"):
        native = Path(os.environ["DOJO_BENCH_NATIVE_ENTRY"]).resolve()
        sys.path.insert(0, str(native.parent))
        import dojo_reset_pair
        dojo_reset_pair.maybe_run = lambda cfg, script: None
        dojo_reset_pair.run_in_shadow = replay
        runpy.run_path(str(native), run_name="__main__")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("fixed", "policy"))
    parser.add_argument("native_entry", type=Path)
    parser.add_argument("native_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cfg = json.loads(Path(os.environ["DOJO_GRPO_NATIVE_CONFIG"]).read_bytes())
    if cfg["gpu"] not in (5, 6) or os.environ.get("DOJO_PRIVATE_GPU_VIEW") != cfg["device_view"]["uuid"]:
        raise RuntimeError("Run in the configured single-GPU device view for this comparison.")
    os.environ["DOJO_BENCH_NATIVE_ENTRY"] = str(args.native_entry.resolve(strict=True))
    sys.argv = [sys.argv[0], *[v for v in args.native_args if v != "--"]]
    wrapper = Path(__file__).resolve()
    if args.kind == "fixed":
        if (ROOT/"closed/armed").exists():
            raise RuntimeError("Use a fresh study directory for the fixed-action comparison.")
        (ROOT/"armed").touch()
        before_native(cfg, wrapper)
    else:
        from closed_pair import before
        (ROOT/"closed").mkdir(exist_ok=True)
        (ROOT/"closed/armed").touch()
        before(cfg, wrapper)


if __name__ == "__main__":
    main()
