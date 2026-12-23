"""Short-circuit *secondary* recovery simulations when the outcome follows from an existing test."""
def stop(ticket,history):
    cut=ticket['cut']
    if ticket['route'] in ('regrasp','prevent'):
        # 12 open, 12 exit, 16 approach, 16 descent, 2 hold, 14 close, 20 lift.
        if cut+92>700:return 'budget'
    if ticket['route'] in ('reopen','place') and 0<=cut<len(history):
        # Same early return as route141_replay.recover, before any actions are issued.
        from route141 import local
        w=history[cut]
        obs=dict(xyz=w[:6].reshape(2,3),contacts=w[17:18].reshape(1,1),grip=w[12:14])
        phase=local(ticket['route'],obs,history[0][:6].reshape(2,3))
        if phase=='inspect':return phase

def rejected(route,proposal):
    # If it ends before step 24 verdict() also rejects it.
    return route in ('regrasp','prevent') and len(proposal)>=12 and round(float(proposal[11,6]),5)<.8

def change(engine,controller):
    before="            ep,arm=self.restore(np.concatenate((past,proposal[:cut-t])))"
    assert engine.count(before)==1
    engine=engine.replace(before,"""            from rules155 import stop
            reason=stop(ticket,self.history)
            if reason:return dict(stop=reason)
"""+before)
    before="                        alt=inspect(cand[-1][:24] if split else cand[-1])"
    assert controller.count(before)==1
    controller=controller.replace(before,"""                        from rules155 import rejected
                        if rejected(route,cand[-1]):
                            np.save(self.ep.out/f'candidate-{t:04d}-{i}.npy',cand[-1])
                            log.append(dict(mode='guided',goals=goals,metrics=dict(open12=round(float(cand[-1][11,6]),5)),why='closed_on_exit',skipped_physics=True))
                            continue
"""+before)
    return engine,controller
