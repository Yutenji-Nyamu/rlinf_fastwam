"""One paired, fixed-B16 timing run after the three prevention evaluations.
No training parameters, formal scores, or ordinary queue entries are changed.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,os,sys,time,traceback

from size_runtime import B

OUT=B/'size-ranking-1207/sim-261214/accel79/paired92'
SOURCE=Path(__file__).resolve().parent
ANCHOR='    end = root/"regrasp-v1/extend-50k/complete.json"'
HOOK='''    if (root/"iteration75/complete.json").is_file() and (TRIAL/"accel79/paired92/request.json").is_file():
        from sim_next92 import after_prevention
        after_prevention(q,root)
'''


def hook(text):
    assert text.count(ANCHOR)==1
    if HOOK+ANCHOR in text:return text
    return text.replace(ANCHOR,HOOK+ANCHOR)


def preflight(directory):
    from sim_screen90 import one
    from sim_live79 import gpu_env
    from sim_screen81 import signature
    directory.mkdir()
    from sim_trial_queue import bound
    sys.path.append(str(Path.home()/'deployment-20261130/dojo-kit-reuse56'))
    from reuse_job import run_bound
    for card in (5,6):
        gpu_env(card)
        part=directory/str(card)
        one(part,card,dry=True)
        name='cabinet-placement75-final-25000'
        assert signature(name,'recenter')==signature(name,'recenter',part/name)
    print('plan verified, no GPU launched')


def after_prevention(q,root):
    from sim_trial_queue import bound
    if (OUT/'launched.json').exists():return
    req=q.read(OUT/'request.json')
    if req['owner']!=os.getpid():return
    scores=q.read(root/'iteration75/complete.json')
    if set(scores.get('prevent75',{}))!={'early','best','final'}:return
    with (OUT/'launched.json').open('x')as f:
        json.dump(dict(start=time.time(),owner=os.getpid()),f)
    t=time.monotonic()
    try:
        sys.path.append(str(Path.home()/'deployment-20261130/dojo-kit-reuse56'))
        q.status('simulator_replay',cases=['placement75-25000-B16'],directory=str(OUT),cards=[5,6])
        def trial(card):
            return bound([q.PY,'-Bu',SOURCE/'sim_screen90.py','predict',OUT/str(card),card],
                         os.environ.copy(),B,OUT/f'card-{card}.log',1200,card)
        with ThreadPoolExecutor(2)as workers:
            list(workers.map(trial,(5,6)))
        from sim_screen90 import join
        join(OUT/'5',OUT/'6')
        elapsed=time.monotonic()-t
        join(OUT/'5',OUT/'6',True)
        audit=q.read(OUT/'5/audit.json')
        result=dict(equal=audit['equal'],score=audit['score'],counts=[audit['fresh'],audit['carried']],
                    seconds=elapsed,differences=audit['differences'])
    except Exception:
        (OUT/'failed.txt').write_text(traceback.format_exc())
        result=dict(error=True)
    q.save(OUT/'returned.json',dict(result,finished=time.time()))


if __name__=='__main__':
    assert sys.argv[1]=='check'
    preflight(Path(sys.argv[2]))
