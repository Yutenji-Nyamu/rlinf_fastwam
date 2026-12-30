"""Run on a scoped RPent GPU after service start. Reuse decisions only on byte-identical views."""
from pathlib import Path
import sys,os,hashlib,json,time,traceback
from unittest.mock import patch
import numpy as np
HERE=Path(__file__).resolve().parent
G=HERE.parents[1]
M=G/'review146';X=M/'xlong186'
def run(key,spool,limited=False):
    v3=limited and os.environ.get('GAR187_REVIEW')=='ten'
    protocol='budget10' if v3 else ('bounded187' if limited else 'onepass187')
    if v3:from reviewlimit187 import budget,feedback
    if limited:from bounded187 import allowance,meaningful,grouped
    t,seed,side=key.split('-'); t=int(t);seed=int(seed)
    assert side in ('pi','x')
    sys.path[:0]=[str(X/'evalext'),str(M/'five182')]
    if side=='x':
        import evalworker as rt
        from memo186 import ScenePlans
        rt._plans=ScenePlans(t,seed)
    else:
        import rollout182 as rt
    from guided187 import frame,put,goals,read,CKPT
    from size_solver_cache import enable
    enable()
    card=int(os.environ['CUDA_VISIBLE_DEVICES'])
    gpu=read(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))
    assert card in (5,6) and gpu['physical_gpu']==card and gpu['marker_path']==os.environ['LD_PRELOAD']
    if side=='pi':
        rt.contract()
        from robots.robotwin.pi05 import Pi05VLAClient
        from rpent.utils.rpc.http_rpc import HttpRpcClient
        client=Pi05VLAClient(HttpRpcClient('http://127.0.0.1:'+str(58200+card)))
        client.validate_contract()
    else:client=rt.Client(card,CKPT[side])
    name=rt.tasks[t]
    os.environ['SIM_TWIN_TASK']=name
    bank=read(rt.D/'tasks'/name/'bank.json')
    row=bank['by_seed'][str(seed)]
    manifest=read(HERE/'packets'/key/'manifest.json')
    assert manifest['t']==t and manifest['seed']==seed and manifest['ckpt']==CKPT[side]
    # Packets supply the immutable scene identity only. The new policy is bound by its own server digest.
    revision=os.environ['GAR187_EVAL_SHA'] if v3 else CKPT[side]
    if v3:assert side=='pi' and len(revision)==64 and revision==read(spool.parent/os.environ['ASTRA187_LEDGER']/'model187.json')['sha256']
    from free187 import STYLE,convert
    mode=spool.parent.name
    assert mode=='v2'
    out=spool.parent/os.environ.get('ASTRA187_LEDGER','live')/key;out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').is_file():return
    put(out/'protocol187.json',dict(protocol=protocol))
    history=[];given=[];call=0
    ep=rt.scene(t,seed,row,bank)
    task=ep.task
    recorder=None
    # Observer attaches after the original ScenePlans adapter, outside all preview logic.
    if side=='x' and (M/'recover187/plans187.py').is_file():
        sys.path.insert(0,str(M/'recover187'))
        from plans187 import bind
        recorder=bind(task)
    tracks=[rt.trace(ep)]
    start=time.monotonic();channel=5
    try:
        while not task.eval_success and ep.step<ep.limit:
            view,img=rt.camera_frame(task,task,True)
            intr,extr=[np.stack([view[k][f] for k in rt.CAM])for f in ('intrinsic_cv','extrinsic_cv')]
            packed=rt.pack(ep,img,row['text'],given)if side=='x'else rt.pack(ep,img,row['text'])
            call+=1
            noise=int.from_bytes(hashlib.sha256(f"{name}:{seed}:{call}".encode()).digest()[:8],"big")%(2**63-1)
            changes=[];prior='';issue=None
            version=1
            tic=time.monotonic()
            # Version 2 allows every representable cell. No top-k slicing.
            gar=dict(channel=channel,budget=640 if mode=='v2' else 4,phase='repair' if changes else 'proposal',available=len(changes),goals=changes)
            req=dict(task=name,seed=seed,call=call,noise_seed=noise,gar=gar)
            rsp=client.predict(dict(packed,_collection_request=req))
            act=np.asarray(rsp['action'])
            assert rsp['request']==req and act.shape==(160,16 if side=='x' else 14) and np.isfinite(act).all()
            latency=time.monotonic()-tic
            rounds=(1+budget(ep.step,ep.limit,len(history))['remaining_here'] if v3 else
                    allowance(ep.step,ep.limit,len(history)) if limited else 1)
            seen=[]
            for version in range(1,rounds+1):
                prior_act=act
                previous_channel=channel
                data,err=frame(row['text'],ep.step,ep.limit,img,rt.trace(ep)[0],act,intr,extr,prior=prior,issue=issue,version=version)
                if mode=='v2':data['plan']='Current style '+next(k for k,v in STYLE.items() if v==channel)+'\n'+data['plan']
                if v3:
                    data['protocol']=protocol
                    data['panel_revision']=revision
                    data['context']=data['context'].replace('No motion is executed by this review.','Review before execution.')
                    data['budget']=budget(ep.step,ep.limit,len(history),version)
                    prev=history[-1]['commit'] if history else {}
                    data['prior']=dict(same_observation=version>1,last=prev.get('status'),
                        rejected=prev.get('rejected',[]),adjusted=prev.get('adjusted',[]),
                        last_edits=history[-1]['answer']['edits'] if version>1 else [],
                        feedback=prev.get('feedback') if version>1 else '')
                elif limited:
                    data['plan']='BOUNDED_187\n'+data['plan']
                    data['context']=data['context'].replace('No motion is executed by this review.','Review before execution.')
                    prior=history[-1]['commit'] if history else {}
                    data['prior']=dict(remaining_here=rounds-version,remaining_total=7-len(history),last=prior.get('status'),
                           rejected=prior.get('rejected',[]),adjusted=prior.get('adjusted',[]),
                           last_edits=history[-1]['answer']['edits'] if version>1 else [])
                else:
                    data['plan']='ONE_PASS_187\n'+data['plan']
                    data['context']=data['context'].replace('No motion is executed by this review.','Your decision is executed immediately.')
                    if history:data['prior']=dict(last_result=history[-1]['commit']['status'],rejected=history[-1]['commit']['rejected'])
                path=out/f'frame-{len(history):03d}.json';put(path,data)
                digest=hashlib.sha256(path.read_bytes()).hexdigest()
                np.save(path.with_suffix('.npy'),act)
                marker=f'{key}.{digest}'
                request=spool/(marker+'.query')
                response=spool/(marker+'.answer')
                same_seed_check=os.environ.get("ASTRA187_LEDGER","").startswith("serial187/lanes")
                if same_seed_check and not response.exists():raise AssertionError("replay input differs "+marker)
                if not response.exists():
                    if not request.exists():os.link(path,request)
                    cutoff=time.monotonic()+900
                    while not response.exists():
                        if time.monotonic()>cutoff:raise TimeoutError('review service')
                        time.sleep(.2)
                ans=read(response)
                assert ans['input_sha']==digest
                transport=rsp.get('gar_audit',{}) if not v3 or version==1 or 'repair_latency' in history[-1] else {}
                if side=='pi'and 'count'in transport:assert transport['count']==len(changes)
                rec=dict(version=version,call=call,input=digest,start=ep.step,noise=noise,latency=latency,
                       service=rt.clean(transport),cached=response.stat().st_mtime<path.stat().st_mtime,
                       channel=channel,goals=changes,answer=ans,wall=time.monotonic()-tic)
                adjusted=[]
                if limited:assert ans['protocol']==protocol
                if v3:assert len(history)<10 and version<=3
                if ans['decision']=='accept':
                    assert not ans['edits'] and ans.get('style','keep')=='keep'
                    status='accepted';bad=[]
                else:
                    assert ans['decision']=='edit'
                    ch=channel if ans['style']=='keep' else STYLE[ans['style']]
                    # An arm and its jaw at the same instant are atomic. Do not
                    # silently separate a failed reach from its corresponding grasp.
                    if limited:
                        changes,bad,adjusted=grouped(side,act,ans['edits'],True)
                    else:
                        groups={}
                        for ed in ans['edits']:
                            groups.setdefault((ed['slot'],ed['arm']),[]).append(ed)
                        bad=[];changes=[]
                        for key2,group in groups.items():
                            try:changes.extend(convert(side,act,group))
                            except (AssertionError,ValueError) as exc:
                                bad.append([*key2,str(exc)[:110]])
                    status='unchanged_invalid'
                    if changes or channel!=ch:
                        channel=ch
                        tic=time.monotonic()
                        gar=dict(channel=channel,budget=640,phase='repair' if changes else 'proposal',available=len(changes),goals=changes)
                        req=dict(task=name,seed=seed,call=call,noise_seed=noise,gar=gar)
                        rsp=client.predict(dict(packed,_collection_request=req))
                        act=np.asarray(rsp['action'])
                        assert rsp['request']==req and act.shape==(160,16 if side=='x' else 14) and np.isfinite(act).all()
                        rec['repair_latency']=time.monotonic()-tic
                        rec['repair_service']=rt.clean(rsp.get('gar_audit',{}))
                        if 'count'in rec['repair_service'] and side=='pi':assert rec['repair_service']['count']==len(changes)
                        status='partial' if bad else 'edited'
                rec['commit']=dict(status=status,rejected=bad,channel=channel,goals=changes)
                np.save(out/f'applied-{len(history):03d}.npy',act)
                assert version>1 or not history or ep.step>history[-1]['start']
                if limited:
                    rec['commit']['adjusted']=adjusted
                    signature=(channel,sorted(json.dumps(x,sort_keys=True)for x in ans['edits']))
                    if v3:
                        rec['budget']=data['budget']
                        changed=channel!=previous_channel or meaningful(side,prior_act,act,ep.limit-ep.step)
                        rec['commit']['feedback']=feedback(status,signature in seen,changed,bad) if ans['decision']=='edit' else ''
                        reason='accept' if ans['decision']=='accept' else 'budget' if version==rounds else 'review_updated_plan'
                    elif ans['decision']=='accept':reason='accept'
                    elif status=='unchanged_invalid':reason='no_valid_changes'
                    elif signature in seen:reason='same_edit'
                    elif version==rounds:reason='budget'
                    elif channel==previous_channel and not meaningful(side,prior_act,act,ep.limit-ep.step):reason='no_material_change'
                    else:reason='review_updated_plan'
                    rec['next']=reason
                    seen.append(signature)
                history.append(rec)
                put(out/'trace.json',history)
                if not limited or reason!='review_updated_plan':break
                latency=rec.get('repair_latency',0.)
                tic=time.monotonic()-latency
            with patch.object(task,'_update_render',lambda:None):
                for a in act:
                    task.take_action(np.array(a,dtype=np.float64),action_type='ee'if side=='x'else 'qpos')
                    ep.step+=1;given.append(a);tracks.append(rt.trace(ep))
                    assert task.take_action_cnt==ep.step
                    if task.eval_success or ep.step>=ep.limit:break
            if recorder is not None:
                receipt=recorder.save(out/'plans.npz')
                put(out/'plans.json',rt.clean(receipt))
            s,w=zip(*tracks)
            np.savez_compressed(out/'executed.npz',commands=given,states=s,world=w)
        success=bool(task.eval_success)
        hold=None
        if os.environ.get("ASTRA187_SETTLE")=="200":
            for _ in range(200):task.scene.step()
            hold=bool(task.check_success())
        put(out/'result.json',dict(t=t,seed=seed,policy=side,revision=revision,state='official',protocol=protocol,steps=ep.step,
            success=success,stable=hold,settle=(200 if hold is not None else 0),wall=time.monotonic()-start,calls=len(history),windows=call,history=history))
    finally:rt.close(ep)
if __name__=='__main__':
    try:run(sys.argv[1],Path(sys.argv[2]))
    except BaseException:traceback.print_exc();os._exit(1)
    sys.stdout.flush();os._exit(0)
