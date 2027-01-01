"""Resume unstarted paired checks from the nearest full training save."""
from pathlib import Path
import time,os,sys,fcntl,subprocess
import priority191 as pr,interlude192 as inter
from early189 import h
old=pr.old
def reviewer():
    heartbeat=inter.V/'round10pi/pc-pi'
    return (heartbeat.exists() and heartbeat.read_bytes()==b'gar190'
            and time.time()-heartbeat.stat().st_mtime<=100 and (inter.G/'hold').is_file())
def checks(fg):
    old.event('resume_experiment',step=old.step)
    inter.parent.step=old.step
    def stage(state,name):
        old.go(state,name)
        inter.mark(name)
    inter.phase=stage
    inter.idle()
    for tag in ('refine','anchor','repeat','production','pivot'):
        d=inter.V/'serial187'/('learn188-dev192-'+tag)
        if (inter.P/(tag+'.ready')).exists() and not(d/'done.json').is_file():
            inter.run_one(tag,fg)
    inter.mark('back_to_training',step=old.step)
def continue_on_same_save():
    fg=h.curr()
    assert fg['name']=='pi187_recovery192' and fg['at']==115000 and h.owner()
    assert h.read(h.CK/'retention118.json')['latest']==115000
    assert h.read(h.T.parent/'recover192/gpu.done')['episodes']==8
    todo=inter.P/'finish-at-115000'
    assert reviewer() and todo.read_text().strip()=='production pivot'
    assert not (inter.P/'claimed-at-115000').exists()
    inter.idle()
    todo.rename(inter.P/'claimed-at-115000')
    pr.setup(115000)
    old.trial=inter.P
    try:checks(fg)
    finally:old.go(fg,'recovery192')

if __name__=='__main__' and sys.argv[1]=='continue':
    continue_on_same_save()
elif __name__=='__main__':
    pr.setup(int(sys.argv[2]))
    old.native.ready=reviewer
    old.trial=inter.P
    old.batch=checks
    assert h.read(inter.V/'serial187/learn188-dev192-brief/done.json')['wins']==30
    assert h.read(h.T/'continuation200/dispatch.json')['state']=='armed'
    assert h.read(h.CK/'retention118.json')['latest']==old.step-500
    assert h.curr()['part']==27 and reviewer()
    with (old.W/'early/lock').open('a+')as once:
        fcntl.flock(once,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1]=='check':print(old.prepare()[0])
        elif sys.argv[1]=='arm':old.take()
        else:raise ValueError
