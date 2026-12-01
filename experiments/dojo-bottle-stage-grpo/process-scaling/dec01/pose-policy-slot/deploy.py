"""Build a Python payload for the existing pinned 5/6 operator."""
import argparse
from pathlib import Path


def payload():
    here = Path(__file__).resolve().parent
    filenames = ("slot.py","pose_job.py","closed_job.py","closed_native.py","closed_policy.py","check_job.py")
    files = {name:(here/name).read_text(encoding="utf-8") for name in filenames}
    files["pose_switch.py"] = (here.parent/"pose-sync/pose_switch.py").read_text(encoding="utf-8")
    for name, body in files.items():
        compile(body, name, "exec")
    submit = (here/"submit.py").read_text(encoding="utf-8")
    combined = submit + "\nprint(json.dumps(submit(" + repr(files) + ")))\n"
    compile(combined, "submit_frozen_pose", "exec")
    return combined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(payload(),encoding="utf-8")
