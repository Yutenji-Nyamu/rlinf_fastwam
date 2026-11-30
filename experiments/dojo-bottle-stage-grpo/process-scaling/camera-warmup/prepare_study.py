"""Export the training-scoped adapter and native reset without changing RoboDojo."""
import argparse
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
if (here/"payload").is_dir():sys.path.insert(0,str(here/"payload"))
from camera_config import setup_module,with_camera_setting

def prepare(entry,native,destination):
    destination.mkdir(parents=True,exist_ok=True)
    for name,text in (("native_entry.py",with_camera_setting(entry.read_text(encoding="utf-8"))),
                      ("camera_warmup.py",setup_module(native.read_text(encoding="utf-8")))):
        compile(text,str(destination/name),"exec")
        (destination/name).write_text(text,encoding="utf-8")

if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("entry",type=Path);args.add_argument("evaluator",type=Path);args.add_argument("destination",type=Path)
    cfg=args.parse_args()
    prepare(cfg.entry,cfg.evaluator,cfg.destination)
