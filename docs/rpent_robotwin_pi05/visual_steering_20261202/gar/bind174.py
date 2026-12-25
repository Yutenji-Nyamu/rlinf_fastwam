"""Private service process. Preserve setup, numerical width guard and model trace."""
import inspect,textwrap
def adapt(fn,changes):
    code=textwrap.dedent(inspect.getsource(fn))
    for a,b in changes:
        if code.count(a)!=1:raise ValueError((fn.__name__,a))
        code=code.replace(a,b)
    scope=dict(fn.__globals__)
    exec(compile(code,fn.__name__+'_h100','exec'),scope)
    return scope[fn.__name__]
def contract():
    from robots.robotwin import pi05
    old=pi05.runtime_contract
    if old()['use_length']==100 and old()['num_steps']==1:return
    pi05.runtime_contract=lambda:dict(old(),use_length=100,num_steps=1)

def install_horizon(policy,resident):
    contract()
    import batched_pi05 as bp
    cls=bp.Pi05VLAFacade
    cls.__init__=adapt(cls.__init__,[('super().__init__()', 'super(Pi05VLAFacade,self).__init__()'),
        ('num_action_chunks = 50','num_action_chunks = 100'),
        ('config.openpi.action_chunk = 50','config.openpi.action_chunk = 100\n    config.openpi.action_horizon = 100')])
    bp.BatchedPi05._predict_group=adapt(bp.BatchedPi05._predict_group,[('(len(rows), 50, 14)','(len(rows), 100, 14)')])
    policy.unpack=adapt(policy.unpack,[('(len(requests), 50, 14)','(len(requests), 100, 14)'),('slot <= 50','slot <= 100')])
