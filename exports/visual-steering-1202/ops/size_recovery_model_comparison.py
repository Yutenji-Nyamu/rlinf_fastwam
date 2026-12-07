"""Compare one tool-free diagnosis per model/effort on the same previously failed robot states."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from size_runtime import OUT
from size_dev_recovery import plan_case, read, save

ROOT=OUT/"model-comparison-1208"
RATES={"gpt-6-luna":(2.5,.25,12.5),"gpt-6.1-terra":(25,1.25,125),
       "gpt-6-sol":(50,5,250),"gpt-6.1-sol":(50,2.5,250),"gpt-6.2-sol":(50,2.5,250),
       "gpt-6-astra":(250,25,1250),"gpt-6.2-astra":(200,10,1000)}
OPTIONS={"gpt-6-luna":("low","medium","high"),"gpt-6.1-terra":("low","medium","high"),
         "gpt-6-sol":("medium",),"gpt-6.1-sol":("medium","high"),"gpt-6.2-sol":("low","medium","high"),
         "gpt-6-astra":("medium",),"gpt-6.2-astra":("medium",)}
CASES=(384062,384065,384073)


def example(seed):
    # The latest full diagnosed report is fixed before comparison and includes
    # the starting scene and actual terminal scene of the failed teacher.
    candidates=sorted((OUT/"feedback/cases").glob(f"size-{seed}-*/attempt-*/case-review.json"))
    if not candidates:
        raise FileNotFoundError(f"No recorded failure for {seed}")
    return candidates[-1].parent


def run_model(model):
    for effort in OPTIONS[model]:
        for seed in CASES:
            dest=ROOT/f"{model}-{effort}-{seed}.json"
            if dest.is_file():
                if read(dest).get("unavailable"):
                    return
                continue
            tag=f"SortingRecoveryComparison-{model}-{effort}-{seed}-1208"
            start=time.time()
            directory=example(seed)
            result=dict(model=model,effort=effort,seed=seed,example=str(directory),tag=tag,start=start)
            try:
                result["proposal"]=plan_case(directory,model=model,effort=effort,tag=tag,
                    destination=ROOT/f".{tag}-proposal")
            except Exception as exc:
                detail=str(exc)
                # Only diagnostic classes are public. The local raw error can contain service addresses.
                lower=detail.lower()
                result["error"]=type(exc).__name__
                result["detail"]=" ".join(detail.split())[:350]
                result["unavailable"]=any(x in lower for x in ("not supported","unsupported model",
                    "does not exist","not available","model_not_found","invalid model","not found for your"))
            result["seconds"]=round(time.time()-start,2)
            save(dest,result)
            if result.get("unavailable"):
                return


def report():
    from usage_by_role import metadata_and_usage
    rows=[read(f) for f in sorted(ROOT.glob("gpt-*.json"))]
    if rows:
        first=min(row["start"] for row in rows)
        dates={day for t in (first,time.time()) for day in
               (datetime.fromtimestamp(t,timezone.utc).date(),datetime.fromtimestamp(t).date())}
        sessions=Path(os.environ["CODEX_HOME"])/"sessions"
        tagged={row["tag"]:row for row in rows}
        for day in dates:
            for file in (sessions/day.strftime("%Y/%m/%d")).glob("*.jsonl"):
                if file.stat().st_mtime<first-8:
                    continue
                with file.open("rb") as stream:
                    start=stream.read(256*1024)
                if b"SortingRecoveryComparison-" not in start:
                    continue
                marker=next((tag for tag in tagged if tag.encode() in start),None)
                if marker is None:
                    continue
                _,context,usage,_=metadata_and_usage(file)
                row=tagged[marker]
                if not usage:
                    continue
                actual=context.get("model")
                row["actual_model"]=actual
                row["actual_effort"]=context.get("effort")
                inp=usage.get("input_tokens",0)
                cached=usage.get("cached_input_tokens",0)
                out=usage.get("output_tokens",0)
                row["tokens"]=dict(input=inp,cached=cached,output=out)
                rates=RATES.get(actual)
                if rates:
                    row["standard_credits"]=round(((inp-cached)*rates[0]+cached*rates[1]+out*rates[2])/1e6,5)
    for r in rows:
        for key in ("example","detail","tag","start"):
            r.pop(key,None)
    save(ROOT/"report.json",dict(cases=CASES,standard_rates=RATES,rows=rows))
    print("Measured",len(rows),"requests",sum("proposal" in r for r in rows),"plans",
          sum("standard_credits" in r for r in rows),"with usage",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",action="store_true")
    args=p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    if not args.report:
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(run_model,OPTIONS))
    report()
