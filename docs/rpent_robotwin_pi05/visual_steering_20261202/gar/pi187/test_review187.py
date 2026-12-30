"""Exercise the production review loop on CPU with stub physics and no model calls. Never writes eval results."""
from pathlib import Path
from types import ModuleType,SimpleNamespace
from unittest.mock import patch
import tempfile,os,json,sys,hashlib,numpy as np
from suite187 import A,V,manifest,verify,w
import review10driver as live
from reviewlimit187 import budget
def trial(tmp,mode):
    key=manifest()[0]
    t,seed,side=key.split('-')
    info=w.read(A/'packets'/key/'manifest.json')
    p=tmp/'v2';box=p/'x';sp=p/'spool'
    for f in [box,sp]:f.mkdir(parents=True,exist_ok=True)
    def put(path,r):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(r))
    put(box/'model187.json',dict(sha256='0'*64))
    put(tmp/'bind.json',dict(physical_gpu=5,marker_path='stub'))
    put(tmp/'tasks/task/bank.json',dict(by_seed={seed:dict(text='test')}))
    class Sim:
        take_action_cnt=0
        eval_success=False
        _update_render=None
        def take_action(self,a,action_type):
            assert action_type=='qpos'
            self.take_action_cnt+=1
    class Model:
        def __init__(self,*args):pass
        def validate_contract(self):pass
        def predict(self,payload):
            req=payload['_collection_request']
            return dict(request=req,action=np.zeros((160,14)),gar_audit=dict(count=len(req['gar']['goals'])))
    ep=SimpleNamespace(step=0,limit=700,task=Sim())
    rt=SimpleNamespace(contract=lambda:None,D=tmp,tasks=['task'],scene=lambda *a:ep,trace=lambda ep:([ep.step],[ep.step]),CAM=['k'],
        camera_frame=lambda *a:({'k':dict(intrinsic_cv=[1],extrinsic_cv=[1])},None),pack=lambda *a:{},clean=lambda x:x,close=lambda *a:None)
    def frame(*a,**kw):
        return dict(context='',plan='',issue=None),0
    def edits(*args):
        return ([dict(slot=10)],[],[]) if mode!='invalid' else ([],[[10,'left','unreachable']],[])
    stubs={'robots.robotwin.pi05':SimpleNamespace(Pi05VLAClient=Model),'rpent.utils.rpc.http_rpc':SimpleNamespace(HttpRpcClient=Model),
        'rollout182':rt,'guided187':SimpleNamespace(frame=frame,put=put,goals=None,read=w.read,CKPT=dict(pi=info['ckpt'])),
        'size_solver_cache':SimpleNamespace(enable=lambda:None),'free187':SimpleNamespace(STYLE=dict(normal=5),convert=None),
        'bounded187':SimpleNamespace(allowance=None,meaningful=lambda *a:False,grouped=edits)}
    def echo(f,request):
        d=w.read(f);b=d['budget']
        if b['block_call']>1:assert d['prior']['feedback']
        if b['block_call']==2 and mode=='invalid':assert '未生效' in d['prior']['feedback']
        if b['block_call']==2 and mode=='flat':assert '几乎' in d['prior']['feedback']
        digest=hashlib.sha256(f.read_bytes()).hexdigest()
        put(request.with_suffix('.answer'),dict(input_sha=digest,decision='accept' if mode=='accept'else'edit',
            edits=[] if mode=='accept'else[dict(slot=10)],style='keep',protocol='budget10'))
    vars=dict(CUDA_VISIBLE_DEVICES='5',RLINF_OPENDW_GPU_SCOPE_MANIFEST=str(tmp/'bind.json'),LD_PRELOAD='stub',
              ASTRA187_LEDGER='x',GAR187_REVIEW='ten',GAR187_EVAL_SHA='0'*64,ASTRA187_SETTLE='0')
    with patch.dict(os.environ,vars),patch.dict(sys.modules,stubs),patch.object(os,'link',echo):
        live.run(key,sp,limited=True)
    d=w.read(box/key/'result.json')
    count=[sum(i['start']==s for i in d['history'])for s in range(0,700,160)]
    assert d['steps']==700 and count==([1]*5 if mode=='accept'else[3,3,2,1,1])
    print(mode,count)
if __name__=='__main__':
    for mode in ('accept','invalid','flat'):
        with tempfile.TemporaryDirectory()as tmp:trial(Path(tmp),mode)
