"""Reusable on-machine replay benchmarks. No GPU is used until --run is supplied."""
import argparse
import json
from pathlib import Path
import sys
import time

import sim_trial_queue as suite
from sim_profile_suite import run_route

# ref and repeat deliberately both use the unmodified control path.
CASES = {
    "TE": ("put_object_cabinet", "12 x 50", "pool", ("force","defer","paired","setup")),
    "TG": ("put_object_cabinet", "1 x 8 x 50", "setup", ("force","defer","paired")),
    "DE": ("put_bottles_into_dustbin", "4 x 200", "repeat", ("kit",)),
    "DG": ("put_bottles_into_dustbin", "2 x 8 x 50", "repeat", ("physics","tail")),
}


def plan(key, compare=False):
    task, work, current, alternatives = CASES[key]
    labels = ["ref", *(alternatives if compare else ()), current]
    if compare and current != "repeat":
        labels.append("repeat")
    return dict(route=key, gpu=suite.CASES[key][0], task=task, work=work,
                active=current, labels=labels)


def once(spec, folder):
    key, labels = spec["route"], spec["labels"]
    box = folder/key
    if key.startswith("T"):
        run_route(key, folder, labels)
        metrics = {label:suite.read(box/label/"summary.json") for label in labels}
        diff = [k for k,d in metrics.items() if any(d["differences"].values())]
        return dict(results=metrics, mismatches=diff)
    metrics = suite.series(key, folder, labels=labels)
    if metrics.get("error") or any("wall_s" not in metrics.get(k,{}) for k in labels):
        raise RuntimeError(f"Check {box} for incomplete Dojo measurements")
    # First cold startup is not the speed reference. Compare optional variants
    # with the warm native repeat too, including image deltas.
    return dict(results=metrics, warm={label:suite.compare(key,box/"repeat",box/label)
                                      for label in labels if label != "repeat"})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs="+", choices=tuple(CASES), help="only in a reserved card slot")
    parser.add_argument("--compare",action="store_true",help="also measure historical candidates")
    args=parser.parse_args()
    specs=[plan(k,args.compare) for k in dict.fromkeys(args.run or CASES)]
    print(json.dumps(specs,indent=2),flush=True)
    if not args.run:
        return
    sys.path.append(str(Path.home()/"deployment-20261130/dojo-kit-reuse56"))
    folder=suite.TRIAL/f"templates-{time.time_ns()}"
    folder.mkdir(mode=0o700)
    print(folder,flush=True)
    suite.save(folder/"plan.json",specs)
    for spec in specs:
        result=once(spec,folder)
        suite.save(folder/(spec["route"]+".json"),result)
        if result.get("mismatches"):
            raise RuntimeError(f"Changed replay data: {result['mismatches']}")


if __name__=="__main__":
    main()
