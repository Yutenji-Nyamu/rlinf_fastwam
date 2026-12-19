"""Test whether two different wrist poses can encode the same XYZ with the existing IK bridge."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from action_bridge import Target, compile_targets, pose_error
from drawer_tools import functions


def probe(robot, actions):
    fk, solve = functions(robot)
    rows = []
    for side, steps, offset in (("left", (28,45,202,249), 0), ("right", (104,118,183), 7)):
        for step in steps:
            q = actions[step-1, offset:offset+6]
            pose = fk(side, q)
            base = Rotation.from_quat(np.roll(pose[3:], -1))
            row = {"side":side, "step":step, "xyz_mm":(pose[:3]*1000).round(3).tolist(), "trials":[]}
            for axis,deg in (("y",20), ("y",-20), ("z",20), ("z",-20)):
                rot = base * Rotation.from_euler(axis, deg, degrees=True)
                p = tuple(np.r_[pose[:3], np.roll(rot.as_quat(),1)])
                item = {"rotation":axis, "deg":deg}
                row["trials"].append(item)
                try:
                    values, mask = compile_targets([Target(side,1,p)], dict(left=q,right=q), solve, fk)
                except ValueError as e:
                    item["error"] = str(e)
                    continue
                q2 = values[0, offset:offset+6]
                d, a = pose_error(fk(side,q2),pose)
                item.update(known=int(mask.sum()), mm=round(d*1000,4), angle_deg=round(np.degrees(a),3),
                            joint_change_deg=np.degrees(q2-q).round(3).tolist())
            rows.append(row)
    return {"demo":0, "rows":rows}


if __name__ == "__main__":
    path=Path(sys.argv[1]).parents[1]/"ops/cabinet_cpu_replay.py"
    api=dict(__name__="__main__",__file__=str(path))
    exec(compile(path.read_text().split('if __name__=="__main__":')[0], str(path),"exec"), api)
    api["enable"]()
    with contextlib.redirect_stdout(io.StringIO()):
        ep=api["restore"](0)
        data=probe(ep.task.robot, np.array(json.load(sys.stdin)))
    print("IK115="+json.dumps(data), flush=True)
    os._exit(0)
