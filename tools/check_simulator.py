"""Check the archived simulator entry point and clean asset contract on a CPU host."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",required=True,type=Path)
    p.add_argument("--report",type=Path)
    a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    paths=[root/"vendor"/n for n in ("robotwin-runtime","rlinf-simulator","rpent","robotwin")]+[root/"inference"]
    sys.path[:0]=[str(v) for v in paths]
    from robotwin import assets,config
    from rlinf.envs.sim.robotwin import robotwin_env
    from robots.robotwin import env_server
    for module,path in ((assets,paths[0]),(robotwin_env,paths[1]),(env_server,paths[2])):
        if not Path(module.__file__).resolve().is_relative_to(path):raise RuntimeError(f"Wrong {module.__name__} import")
    assets.validate_root(a.assets)
    clean=config.load_task_config("demo_clean")
    if not clean:raise ValueError("Empty simulator scene config")
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,paths)),CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable,"-B",str(root/"inference/size_eval_episode.py"),"--help"],
                   env=env,check=True,stdout=subprocess.DEVNULL)
    report=dict(entrypoint="size_eval_episode",config="demo_clean",assets_valid=True,all_simulator_imports_from_backup=True)
    print(json.dumps(report))
    if a.report:a.report.write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":
    main()
