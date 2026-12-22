"""Search a smaller change on the same successful path when stronger edits destabilize release."""
from high152 import *
def job():
    from cabinet_preview75 import api
    from planner119 import Arm
    sim=api();d=H/'extra152';d.mkdir(exist_ok=True)
    seed,kind=[(223,'fast'),(144,'fast'),(223,'careful'),(53,'lift_high')][int(sys.argv[2])]
    with np.load(H/f'variants152/{seed}-normal.npz') as r:
        q,e=r['commands'],json.loads(str(r['events']))
    with contextlib.redirect_stdout(io.StringIO()):arm=Arm(sim['restore'](seed).task.robot,'left')
    status={}
    for j in range(9):
        with contextlib.redirect_stdout(io.StringIO()):
            if kind=='lift_high':
                h=[.075,.085,.055,.070,.045,.035,.030,.025,.02][j]
                v,ev,t=high(arm,q,e,h)
            else:
                from high152 import adjust
                sub=['front','across','approach','pull','lift']if kind=='fast' else ['align','pick','place','lift']
                # Keep one or two of the sensitive stages at the original rate.
                omit={sub[j%len(sub)]}
                if j>=len(sub):omit.add(sub[1])
                small={k:a for k,a in e.items() if k not in omit}
                v,ev,t=adjust(q,small,kind)
                for key in omit:ev[key]=[int(np.searchsorted(t,x-1))+1 for x in e[key]]
            a,tcp,xyz=run(sim,seed,v,ev)
        tag=kind+str(j)
        print(seed,tag,a,flush=True)
        status[tag]=a
        if a['win']and a['ok']:
            save(d,seed,tag,a,v,ev,t,tcp,xyz);break
    (d/f'{seed}-{kind}.json').write_text(json.dumps(status))
    os._exit(0)
if __name__=='__main__':job()
