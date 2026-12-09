"""Append one retain-12, micro-16 comparison to an existing controlled B32 trial."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from omegaconf import OmegaConf
from size_batch32_policy import publish, recipe
from size_batch32_trial import launch, summarize


LAYERS = tuple(i for i in range(18) if i%3 in (1,2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="The original comparison.json, with shared/ beside it")
    parser.add_argument("--profile", action="store_true", help="Record one additional untimed full update")
    parser.add_argument("--install-exact", type=Path, help="Install the best matched mode from all measured cases")
    args=parser.parse_args()
    path=args.report.resolve()
    original=json.loads(path.read_text())
    cases=original["cases"]
    if original["global_batch"]!=32 or not any(c["mode"]=="retain18-micro8" for c in cases):
        parser.error("Wait for the original three B32 cases before extending the report")
    baseline=next(c for c in cases if c["status"]=="ok" and c["mode"]==c["reference"])
    if baseline["mode"]!="retain6-micro16":
        parser.error("This same-microbatch comparison requires the recorded retain6/micro16 reference")
    shared=path.parent/"shared"
    needed=[f"batch-{step}-rank-{rank}.pt" for step in range(2) for rank in range(2)]
    needed.extend(f"initial-rank-{rank}.pt" for rank in range(2))
    if not all((shared/name).is_file() for name in needed):
        parser.error("Original input windows or initial parameter shards are missing")
    cfg=OmegaConf.load(original["config"])
    cfg.actor.prompt_length=original["prompt_rows"]
    if recipe(cfg)!=original["recipe"]:
        parser.error("The launch config no longer matches the original comparison")
    options=SimpleNamespace(output=path.parent, prompt_length=original["prompt_rows"],
                            checkpoint=original["checkpoint"], warmup=original["warmup"],
                            steps=original["timed_updates"], profile=args.profile)
    combined=path.parent/"comparison-12.json"
    if not combined.is_file():
        case,result=launch(options,cfg,12,16,layers=LAYERS)
        if result is None:
            result=summarize(case,path.parent/baseline["mode"])
            if result["layers"]!=list(LAYERS):
                raise ValueError("Worker receipts do not match the twelve requested layers")
        original["cases"]=[*cases,result]
        original["extended_from"]=str(path)
        partial=combined.with_suffix(".partial")
        partial.write_text(json.dumps(original,indent=2))
        partial.replace(combined)
    if args.install_exact:
        print(publish(combined,args.install_exact,[]) or "Existing production settings retained")
    print(combined)


if __name__=="__main__":
    main()
