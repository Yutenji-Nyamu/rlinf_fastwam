"""CPU protocol checks for three real checkpoint directories and simulated interventions."""
import os,json,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from react_eval142 import Controller
from eval142 import bind, HERE


def verify(ops,models):
    a,group=bind(ops)
    import resident141,eval142_policy,gar_policy119
    eval142_policy.adapt(resident141)
    from matrix142 import matrix
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        matrix(out,models,a,group,'plan')
        seq=[]
        for item in sorted(out.glob('runtime-*/k*/episode119.py')):
            src=item.read_text()
            assert src.count('finish142(')==1 and 'denoising_steps=1' in src
            if item.parent.name=='k5':
                assert '.consider(' in src and 'self.gar119.stop(' in src
            if item.parent.name=='k6':
                assert 'from planner119 import Planner' in src and 'self.gar119.record' not in src
            seq.append(item.parent.name)
        assert len(seq)==19
        paths={str(j):str(out/f'{j}.log') for j in range(7)}
        order=[5,0,6,3,1,4,2]
        def req(ch):
            cap=min(ch,4)
            return dict(task='put_object_cabinet',seed=5,call=3,noise_seed=7,
                        gar=dict(channel=ch,available=0,goals=[],budget=cap))
        service=SimpleNamespace()
        def fake(rows):
            r=rows[0][resident141.REQ]
            assert all(row[resident141.REQ]['gar']['channel']==r['gar']['channel'] for row in rows)
            assert service.metrics==Path(paths[str(r['gar']['channel'])])
            gar_policy119.unpack([row[resident141.REQ] for row in rows])
            return [r['gar']['channel']]*len(rows)
        assert resident141.infer(service,[{resident141.REQ:req(k)} for k in order],
                fake,gar_policy119.unpack,dict(routes=paths))==order
        ep=SimpleNamespace(out=out,step=200,seed=5,policy=Mock())
        engine=Mock()
        ctrl=Controller(ep,engine)
        x=np.zeros((50,14))
        head=dict(call=5,noise_seed=122,gar=ctrl.plan({},4))
        d=dict(route='release',cut=242,goals=[])
        engine.plan.return_value=d,None,None
        assert ctrl.consider(head,{},None,x)[2] is x
        assert ctrl.stop(242) and not ctrl.stop(241)
        ep.step=242
        goal=dict(slot=1,offset=6,role='release',values=[1.])
        engine.takeover.return_value=dict(d,goals=[goal]),None,None
        head=dict(call=6,noise_seed=45,gar=ctrl.plan({},4))
        assert head['gar']['goals']==[goal]
        ctrl.consider(head,{},None,x)
        ep.step=292
        head=dict(call=7,noise_seed=89,gar=ctrl.plan({},4))
        engine.plan.return_value=dict(route='place',cut=292,goals=[goal]),None,None
        def predict(inputs):
            r=inputs[resident141.REQ]
            assert r['noise_seed']==89 and r['call']==7
            return dict(request=r,action=np.full_like(x,.75))
        ep.policy.predict.side_effect=predict
        rerun,_,cmd=ctrl.consider(head,{},None,x)
        assert rerun['gar']['goals']==[goal] and cmd[0,6]==.75
        assert np.array_equal(np.load(out/'proposal-0292.npy'),x)
        ctrl.close()
        assert engine.close.called and ep.policy.predict.call_count==1
        print('CHECK_MATRIX',json.dumps(dict(entries=len(seq),channel_order=order,
                proposal_cut=242,left_open=1,regenerated=.75,videos=len(seq))))


if __name__=='__main__':
    verify(Path(sys.argv[1]),[Path(f) for f in sys.argv[2:]])
