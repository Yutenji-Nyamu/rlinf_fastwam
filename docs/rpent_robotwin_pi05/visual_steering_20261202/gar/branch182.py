"""Only for the four new tasks. Keep the chosen forecast scene and avoid repeating the same physics."""
from preview182 import measure,decision,activate
from world182 import close,patch,world,np
from fast156 import PlannerCache

class Branch:
    def __init__(self,initial,scene,trace):
        assert initial.t in range(1,5)
        self.base=initial
        self.current=initial
        self.scene=scene
        self.trace=trace
        self.origin=world(initial)[1]
        self.planner=PlannerCache()
        initial.tick=activate(initial.task,self.planner)
        self.spare=None
        self.windows=[]
        self.used=0
        self.replayed=0

    def check(self,ep,past,plan,advice):
        assert ep is self.current and ep.step==len(past)
        if advice:
            self.here=world(ep)[1]
            self.windows.clear()
            trial=ep
        else:
            # Use an independent, native reset for the alternate. No incomplete contact snapshots.
            trial=self.spare=self.scene()
            trial.out=ep.out;trial.policy=ep.policy
            trial.tick=activate(trial.task,self.planner)
            with patch.object(trial.task,'_update_render',trial.tick):
                for cmd in past:
                    trial.task.take_action(np.array(cmd,dtype=float),action_type='qpos')
            self.replayed+=len(past)
            assert trial.task.take_action_cnt==len(past) and not trial.task.eval_success
        states=[]
        with patch.object(trial.task,'_update_render',trial.tick):
            roll=measure(trial,ep.seed,past,self.here,np.asarray(plan[:ep.limit-ep.step],float),
                         self.origin,lambda e:states.append(self.trace(e)))
        self.windows.append(states)
        return decision(trial,roll,advice)

    def take(self,accepted):
        if accepted:
            assert self.spare is not None
            self.current,self.spare=self.spare,self.current
        if self.spare is not None and self.spare is not self.base:close(self.spare)
        self.spare=None
        scene=self.current
        scene.step=int(scene.task.take_action_cnt)
        chosen=self.windows[int(accepted)]
        self.used+=len(chosen)
        assert self.used==scene.step
        return scene,chosen

    def close(self):
        for ep in (self.current,self.spare):
            if ep is not None and ep is not self.base:close(ep)
