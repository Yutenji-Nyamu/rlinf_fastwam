"""One saved-checkpoint interlude to verify RPent's real observation and planner boundary."""
import sys,subprocess,fcntl
import priority191 as pr
from early189 import h,idle
o=pr.old
p=h.T/'prompt192'
def ready():
    return ((p/'fixed/5-0/compare.json').is_file() and (p/'fixed/6-0/compare.json').is_file()
            and (p/'compact/5-0/arrays.npz').exists() and (p/'compact/6-0/arrays.npz').exists()
            and not (p/'toolcheck/validated.json').exists()
            and (o.W/'fixed192.py').is_file() and h.read(h.T/'continuation200/dispatch.json')['state']=='armed')
def run(fg):
    idle()
    assert ready() and h.owner()
    o.go(fg,'speed192')
    o.event('fixed_tool_commands',step=o.step)
    with (p/'toolcheck.log').open('ab')as log:
        proc=subprocess.run([sys.executable,'-Bu',o.W/'fixed192.py','test','tools',str(o.step)],cwd=o.W,
                            stdin=subprocess.DEVNULL,stdout=log,stderr=log)
    idle()
    o.event('tested',code=proc.returncode,step=o.step)
if __name__=='__main__':
    pr.setup(int(sys.argv[2]))
    o.trial=p
    o.native.ready=ready
    o.batch=run
    assert h.curr()['part']==27 and ready()
    assert h.read(h.CK/'retention118.json')['latest']==o.step-500
    with (o.W/'early/lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1]=='check':print(o.prepare()[0])
        elif sys.argv[1]=='arm':o.take()
        else:raise ValueError
