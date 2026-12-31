"""Offline test of the same review loop, with fixed stubbed requests. Does not contact a service."""
import hashlib,sys,os,tempfile,time,types,json
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as NS
import numpy as np
import trial190 as trial
from short190 import reserve
from reviewlimit187 import budget
def check():
    # A previously legal spending plan always has identical limits.
    pairs=0
    for limit in [500,700,800]:
        for step in range(limit):
            for used in range(10):
                assert 0<=reserve(step,limit,used)['remaining_here']<3
                for version in range(1,min(3,used+1)+1):
                    try:prev=budget(step,limit,used,version)
                    except ValueError:continue
                    assert prev==reserve(step,limit,used,version)
                    pairs+=1
    print('unchanged states',pairs)
    raw=[]
    def capture(s,*args):raw.append(s);return compile(s,*args)
    trial.compile=capture
    trial.driver()
    text=raw[0]
    core=text[text.index('        while not task.eval_success'):text.index('        success=bool(task.eval_success)')]
    import textwrap
    core=compile(textwrap.dedent(core),'test-loop','exec')
    for limit in [500,700,800]:
        for length in [7,160]:
            with tempfile.TemporaryDirectory()as d:
                out=Path(d)/'ten-unit'/'scene'
                out.mkdir(parents=True)
                spool=Path(d)
                key='1-70-pi'
                task=NS(eval_success=False,take_action_cnt=0,_update_render=None)
                def take(a,**kw):task.take_action_cnt+=1
                task.take_action=take
                ep=NS(limit=limit,step=0)
                def put(p,obj):
                    p.write_text(json.dumps(obj))
                    if not p.name.startswith('frame-'):return
                    h=hashlib.sha256(p.read_bytes()).hexdigest()
                    res=dict(input_sha=h,decision='accept',style='keep',edits=[],note='',protocol='budget10',until=length,draft=0)
                    (spool/f'{key}.{h}.answer').write_text(json.dumps(res))
                rt=NS(CAM=['head'],trace=lambda ep:([0]*26,[0]),clean=lambda x:x,pack=lambda *a:{},
                    camera_frame=lambda *a:({'head':dict(intrinsic_cv=[0],extrinsic_cv=[0])},[0]))
                client=NS(predict=lambda x:dict(request=x['_collection_request'],action=np.zeros((160,14))))
                hst=[]
                ns=dict(globals(),**locals())
                ns.update(budget=reserve,history=hst,mode='v2',given=[],tracks=[rt.trace(ep)],noise=0,seed=70,
                         revision='a'*64,t=1,side='pi',name='handover',channel=5,STYLE={'normal':5},protocol='budget10',
                         row=dict(text='unit'),recorder=None,v3=True,limited=True,call=0,describe=trial.describe,
                         read=lambda f:json.loads(f.read_bytes()),frame=lambda *a,**kw:(dict(context='',plan='unit'),0),
                         meaningful=lambda *a:False)
                exec(core,ns)
                assert ep.step==limit
                extra=hst[-1].get('autonomous_tail',[])
                count=len(hst)
                assert count==min(10,(limit+length-1)//length)
                assert len(list(spool.glob('*.answer')))==count
                assert sum(x['executed']for x in hst+extra)==limit
                assert bool(extra)==(length==7)
                print('limit',limit,'chunk',length,'reviews',count,'auto',len(extra),'steps',ep.step)
if __name__=='__main__':check()
