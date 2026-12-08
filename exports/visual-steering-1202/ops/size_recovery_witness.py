"""Replay a real failure and record the official planner's requested and reached placement poses."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from size_runtime import AP, B, OUT, environment


def run(args):
    from size_dev_recovery import native_attempt, read, save
    from size_dev_teacher import SizeTeacher, StageFailure

    items = read(OUT / "feedback/base/inputs.json")["items"]
    item = next(i for i in items if not i["success"] and i["seed"] == args.seed and
                any(Path(p).parent.name == args.branch for p in i["origins"]))
    source = next(Path(p) for p in item["origins"] if Path(p).parent.name == args.branch)
    trial = OUT / "teacher-comparison-1208" / args.trial / f"{args.branch}-{args.seed}"
    trial.mkdir(parents=True, exist_ok=True)
    if (trial / "native-success.json").exists():
        return
    if (trial / "replay.json").exists():
        raise ValueError("Use a new trial name to preserve the previous replay")
    entry = read(args.entry) if args.entry else item["entry"]
    save(trial / "entry.json",entry)
    if args.entry and args.entry.with_name("case-plan.json").is_file():
        save(trial / "case-plan.json",read(args.entry.with_name("case-plan.json")))
    official = SizeTeacher.run_stage

    def trace(teacher,arm,name,stage,**kwargs):
        if stage != "place_actor":
            return official(teacher,arm,name,stage,**kwargs)
        robot = teacher.task.robot
        plan = getattr(robot, arm + "_plan_path")
        report = dict(arm=arm,block=name,temporary=teacher.temporary,
                      table_goal=kwargs["target_pose"][:3],
                      wrist_start=getattr(robot,"get_"+arm+"_ee_pose")(),segments=[])
        def queried(target,*a,**k):
            q=plan(target,*a,**k)
            report["segments"].append(dict(wrist_goal=list(map(float,target)),status=str(q["status"])))
            return q
        try:
            with patch.object(robot,arm+"_plan_path",queried):
                return official(teacher,arm,name,stage,**kwargs)
        finally:
            with (trial/"placement-paths.jsonl").open("a") as stream:
                stream.write(json.dumps(report,default=lambda x:x.tolist())+"\n")
    try:
        with patch.object(SizeTeacher,"run_stage",trace):
            native_attempt(source,trial,entry)
        print("native success",trial,flush=True)
    except StageFailure as exc:
        print("native stage failure",exc,flush=True)


if __name__ == "__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("trial")
    cli.add_argument("branch",choices=("A","B"))
    cli.add_argument("seed",type=int)
    cli.add_argument("--entry",type=Path)
    cli.add_argument("--gpu",type=int,choices=(5,6),required=True)
    cli.add_argument("--worker",action="store_true")
    args=cli.parse_args()
    if not args.worker:
        os.chdir(B/"rpent")
        os.execve(AP,[AP,"-uB",str(Path(__file__).resolve()),*sys.argv[1:],"--worker"],environment(args.gpu))
    run(args)
