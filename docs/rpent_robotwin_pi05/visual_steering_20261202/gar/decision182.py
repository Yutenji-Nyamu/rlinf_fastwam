"""One physical acceptance function for drawer recovery. No vision shortcut in this module."""
import numpy as np

def select(route,decision,t,ready,original,inspect,predict,folder):
    """A fresh action, optionally followed by full and reduced guided candidates."""
    from rules155 import rejected
    from verify148 import reduced,verdict
    log=[]
    goals=decision['goals']
    if route in ('prevent','regrasp') and 700-t>=74:
        clear=[g for g in goals if g['slot']<=24]
    else:
        clear=[]
    if clear:
        goals=clear
        decision=dict(decision,goals=goals)
    actions=original[-1]
    # The verdict for these three routes depends only on the proposed replacement.
    bypass=route in ('regrasp','prevent','reacquire')
    base={} if bypass else inspect(actions)
    choice=verdict(route,base)
    log.append(dict(mode='fresh' if ready else 'original',metrics=base,why=choice,**({'skipped_comparison':True} if bypass else {})))
    if choice!='compare':return original,choice,log,decision,False
    np.save(folder/f'proposal-{t:04d}.npy',actions)
    for i,requested in enumerate([goals,*reduced(route,goals)]):
        cand=predict(requested)
        q=cand[-1]
        if rejected(route,q):
            record=dict(metrics=dict(open12=round(float(q[11,6]),5)),why='closed_on_exit',skipped_physics=True)
        else:
            alt=inspect(q[:24] if clear else q)
            record=dict(metrics=alt,why=verdict(route,base,alt))
        np.save(folder/f'candidate-{t:04d}-{i}.npy',q)
        log.append(dict(mode='guided',goals=requested,**record))
        if record['why']=='accept':
            return cand,'regenerated',log,decision,bool(clear)
    return original,'rejected',log,decision,False
