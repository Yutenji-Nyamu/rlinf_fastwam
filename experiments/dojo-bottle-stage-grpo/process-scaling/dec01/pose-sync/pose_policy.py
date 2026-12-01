"""Apply the earlier frozen π0.5 same-noise comparison to two layouts at actions 200/700."""
import json
from pathlib import Path
import sys

if __name__=="__main__":
    formal,box,gpu=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])
    kit=Path.home()/"deployment-20261130/dojo-kit-reuse56"
    sys.path.insert(0,str(kit))
    path=kit/"policy_compare.py"
    source=path.read_text()
    if source.count("len(lhs) == 4")!=1 or source.count("after_actions=50*frame")!=1:
        raise ValueError("Check the earlier frozen policy comparison source")
    source=source.replace("len(lhs) == 4","len(lhs) in (1,2)").replace("after_actions=50*frame","after_actions=(200,700)[frame]")
    symbols={"__name__":"pose_reference_policy"}
    exec(compile(source,str(path),"exec"),symbols)
    result=symbols["compare_actions"](formal,box/f"g{gpu}-base",box/f"g{gpu}-end")
    (box/"policy.json").write_text(json.dumps(result))
