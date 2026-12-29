"""Private worker imitating cuRobo 0.7.8 SampleLib construction only for
single-source configurations. The original get_samples, active sub-library,
seeds, solver and simulation time are unchanged. No trajectory is cached.
"""
from collections import Counter
stats=Counter()

def enable():
    from curobo.opt.particle import parallel_mppi as module
    from curobo.util.sample_lib import (BaseSampleLib,SampleLib,
                                        HaltonSampleLib,StompSampleLib)
    if module.SampleLib is not SampleLib:
        assert getattr(module.SampleLib,'only186',False)
        return

    class ActiveOnly(SampleLib):
        only186=True
        def __init__(self,config):
            keep=[k for k,r in config.sample_ratio.items() if r!=0.0]
            if keep==['stomp'] and config.sample_ratio[keep[0]]==1.0:
                BaseSampleLib.__init__(self,config)
                self.stomp_sample_lib=StompSampleLib(config)
                self.sample_fns={'stomp':self.stomp_sample_lib.get_samples}
                stats['stomp']+=1
            elif keep==['halton'] and config.sample_ratio[keep[0]]==1.0:
                BaseSampleLib.__init__(self,config)
                self.halton_sample_lib=HaltonSampleLib(config)
                self.sample_fns={'halton':self.halton_sample_lib.get_samples}
                stats['halton']+=1
            else:
                super().__init__(config)
                stats['normal']+=1
    module.SampleLib=ActiveOnly
