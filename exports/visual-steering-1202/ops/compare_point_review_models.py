"""Compare the rendered targets of cheaper model/effort choices on identical saved observations."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys

import probe_point_review_effort as probe

ROOT = probe.DATA / 'point-model-comparison-1206'
CASES = [('natural-plate-check-1206', 'place_container_plate'),
         ('collected-random-review-1206/natural_success-stamp_seal-100036', 'stamp_seal'),
         ('collected-random-review-1206/recovered-handover_mic-100035', 'handover_mic')]
SETTINGS = [('gpt-6-luna','medium'), ('gpt-6-luna','low')]


def run_one(index, setting):
    from unittest.mock import patch
    model,effort=SETTINGS[setting];pair=CASES[index]
    dest=ROOT/model/effort; dest.mkdir(parents=True,exist_ok=True); probe.OUT=dest
    path=dest/(pair[1]+'.json')
    if path.exists() and json.loads(path.read_text()).get('status')=='reviewed':return
    os.environ.update(probe.read(probe.BASE/'inference-environment.json'))
    os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.pop('CODEX_SERVICE_TIER',None)
    os.chdir(probe.BASE/'rpent');sys.path[:0]=[str(probe.BASE/'data'),str(probe.BASE/'inference'),str(probe.BASE/'rpent')]
    sys.path.append('/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/lib/python3.11/site-packages')
    import model_budget,review_destination_points
    try:
        with patch.object(review_destination_points,'probe_config',lambda role,**kw:model_budget.probe_config(role,model=model,effort=effort)):
            item=probe.one(pair)
        item['effort']=effort
    except Exception as exc:
        item=dict(task=pair[1],model=model,effort=effort,status='error',error=type(exc).__name__+' '+str(exc)[:220])
    path.write_text(json.dumps(item,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--case',type=int);parser.add_argument('--setting',type=int);parser.add_argument('--launch',action='store_true');args=parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    if args.launch:
        from fcntl import flock,LOCK_EX,LOCK_NB
        lock=(ROOT/'running.lock').open('a');flock(lock,LOCK_EX|LOCK_NB)
        with (ROOT/'batch.log').open('a') as log:
            child=subprocess.Popen([sys.executable,'-Bu',__file__],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
        print(json.dumps({'pid':child.pid}));sys.exit()
    if args.case is not None:
        run_one(args.case,args.setting);sys.exit()
    def work(pair):
        subprocess.run([sys.executable,'-Bu',__file__,'--case',str(pair[0]),'--setting',str(pair[1])],check=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(work,[(i,j) for j in range(len(SETTINGS)) for i in range(len(CASES))]))
