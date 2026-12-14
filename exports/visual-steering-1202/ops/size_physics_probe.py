"""Debug a teacher on real physics without encoding three image streams. Its receipt is diagnostic only."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import sys
from unittest.mock import patch

from size_runtime import B, AP, OUT, environment


def run(args):
    import sapien
    from robots.robotwin import recovery_capture
    from size_dev_recovery import native_attempt, read, save
    from size_dev_teacher import StageFailure
    path=OUT/"stage-probes-1208"/args.trial/f"{args.branch}-{args.seed}"
    if (path/"physics-verdict.json").is_file():
        return
    path.mkdir(parents=True,exist_ok=True)
    policy=OUT/"evaluation96/base/formal"/args.branch/f"seed-{args.seed}"
    original=read(args.entry)
    save(path/"entry.json",original)
    if args.entry.with_name("case-plan.json").is_file():
        save(path/"case-plan.json",read(args.entry.with_name("case-plan.json")))
    actions=[]
    def record(_directory,labels,index,_before,action,_after,status):
        actions.append(dict(step=int(index),stage=labels["stage"],block=labels["block"],
                            arm=labels["arm"],target=labels["target_xyz"]))
    set_shader=sapien.render.set_camera_shader_dir
    with ExitStack() as patches:
        patches.enter_context(patch.object(sapien.render,"set_camera_shader_dir",lambda _:set_shader("default")))
        patches.enter_context(patch.object(recovery_capture,"capture_before",lambda *_a,**_k:{}))
        patches.enter_context(patch.object(recovery_capture,"record_step",record))
        reason=None
        try:
            native_attempt(policy,path,original)
        except StageFailure as e:
            reason=str(e)
        success=path/"native-success.json"
        if success.is_file():
            success.replace(path/"physics-success.json")
        save(path/"physics-verdict.json",dict(success=reason is None,reason=reason,
             prefix=original["prefix"],executed=len(actions),replay=read(path/"replay.json"),trainable=False))
        save(path/"actual-stages.json",actions)
        print(read(path/"physics-verdict.json"),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trial")
    cli.add_argument("branch",choices=("A","B"))
    cli.add_argument("seed",type=int)
    cli.add_argument("--entry",type=Path,required=True)
    cli.add_argument("--gpu",type=int,choices=(5,6),required=True)
    cli.add_argument("--worker",action="store_true")
    args=cli.parse_args()
    if not args.worker:
        os.chdir(B/"rpent")
        os.execve(AP,[AP,"-uB",str(Path(__file__).resolve()),*sys.argv[1:],"--worker"],environment(args.gpu))
    run(args)
