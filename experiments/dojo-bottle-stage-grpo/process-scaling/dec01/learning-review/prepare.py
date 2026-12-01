"""Package the aggregate timing references with the read-only native analysis for stdin."""
import argparse
import json
from pathlib import Path


def build(source):
    receipts=json.loads(source.read_bytes())
    anchors=[dict(round=r["round"],won=r["won"],tb={k:v for k,v in r["tb"].items() if k.startswith("train/actor/")},
                  times=[[side[1] for side in pair] for pair in r["waves"]]) for r in receipts["rounds"]]
    code=Path(__file__).with_name("stage_review.py").read_text(encoding="utf-8").split('if __name__=="__main__":')[0]
    return code+"\nprint(json.dumps(run("+repr(anchors)+"),allow_nan=False))\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("overnight",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.write_text(build(args.overnight),encoding="utf-8")
