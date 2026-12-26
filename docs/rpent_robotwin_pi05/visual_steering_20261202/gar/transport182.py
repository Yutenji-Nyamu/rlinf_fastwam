"""Run protocol checks inside the policy and simulator virtual environments, without allocating GPUs."""
from pathlib import Path
import sys,json,os
A=Path(__file__).resolve().parent;M=A.parent;G=M.parent;B=G.parents[2];E=G/'eval182ext';O=B/'ops'
sys.path[:0]=list(map(str,(E,O,G/'native141',A,M)))
from world182 import read,D,tasks
import bind174
def policy():
    import eval142_policy as p,resident141 as res,gar_policy119 as policy
    sys.path.insert(0,str(policy.GAR))
    sys.path.insert(0,str(E))
    p.adapt(res)
    bind174.install_horizon(policy,res)
    from robots.robotwin.pi05 import runtime_contract
    assert runtime_contract()['use_length']==160
    from react_eval142 import plan_of
    from preview182 import target
    for t in tasks:
        for ch in (5,6,7,8):
            rows=[]
            for slot in (1,50,51,100,101,159,160):
                rec=plan_of('test',[target(slot,7,[.5]*6,'lift'),target(slot,6,.3,'open')])
                rows.append(dict(gar=dict(rec,channel=ch),task=t))
            a,m,e=policy.unpack(rows)
            assert m.shape==(7,160,14)and m.sum()==49 and a.shape==m.shape and len(e)==7
    print('PASS policy',160,20*7)
def lane():
    import rollout182,verify148,pool140_index
    from preview182 import Link
    assert verify148.Controller.horizon==160
    assert len(pool140_index.select([('lift',160,0)],0,160,4))==1
    from cabinet_collect113 import cpu_env
    assert cpu_env()['CUDA_VISIBLE_DEVICES']==''
    print('PASS lane',rollout182.tasks)
if __name__=='__main__':
    if sys.argv[1]=='service':policy()
    else:lane()
