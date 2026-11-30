"""Assemble the isolated simulator entry from the same adapter used by training."""
import argparse
from pathlib import Path
import shutil
from planner_config import configured_entry

def assemble(entry,shared,dest):
    dest.mkdir(parents=True,exist_ok=True)
    text=configured_entry(entry.read_text(encoding="utf-8"))
    for anchor,replace in (
        ("        env = factory(config, app, **kwargs)",
         "        from ab_native import build, instrument\n        env = build(factory, config, app, cfg, kwargs)"),
        ("            loop = NativeLoop(env, cfg)",
         "            loop = NativeLoop(env, cfg)\n            from settle_probe import install\n            install(loop)\n            instrument(loop)")):
        if text.count(anchor)!=1:raise ValueError(f"Missing expected entry: {anchor}")
        text=text.replace(anchor,replace)
    compile(text,str(entry),"exec")
    (dest/"trial_entry.py").write_text(text,encoding="utf-8")
    for name in ("ab_runner.py","ab_native.py","policy_ab.py","report_ab.py"):
        body=(shared/name).read_text(encoding="utf-8")
        if name=="report_ab.py":
            body=body.replace('("base","repeat","planner-off","tree-off")','("base","short150","zero","repeat")')
        if name=="policy_ab.py":
            anchor="    if actual!=lanes:"
            body=body.replace(anchor,'    dump(box/"reset-audit.json",dict(requested=lanes,actual=actual,digests=digests))\n'+anchor)
        (dest/name).write_text(body,encoding="utf-8")
    for name in ("settle_probe.py","gripper_probe.py","study_job.py"):
        script=Path(__file__).with_name(name)
        if script.resolve()!=(dest/name).resolve():shutil.copy2(script,dest/name)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("entry","shared","dest"):parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    assemble(args.entry,args.shared,args.dest)
