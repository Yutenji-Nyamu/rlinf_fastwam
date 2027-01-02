"""Dedicated direct RPent client. No inference until the pi182 comparison has finished."""
from pathlib import Path
import sys,os,time,json,hashlib,inspect,msvcrt
Q=Path(__file__).resolve().parent
sys.path[:0]=[str(Q.parent/'x185/astra187'),str(Q.parent/'astra186')]
import relay187 as relay
import rpent186_drawer as dr
from rpent_feedback import planner_history
DEST=relay.CACHE/'pure188'
def planner(scene,folder):
    scope=dict(vars(dr),PCROOT=folder,TASK=scene['text'],planner_history=planner_history)
    src=inspect.getsource(dr.planner)
    src=src.replace('Maximum native actions 700.',f"Maximum native actions {scene['limit']}.")
    if scene['t']:src=src.replace('Keep the drawer open during placement. ','')
    src=src.replace('json.dumps([f["decision"]|{"result":f["receipt"]["data"]} for f in trace[-14:]],allow_nan=False)','planner_history(obs,trace)')
    assert 'planner_history(obs,trace)'in src and 'low' in src and '--no-subagents' in src
    exec(compile(src,'rpent-planner188','exec'),scope)
    return scope['planner']
def review(x,folder,t):
    from contact188 import hint
    import reviewlimit187
    from copy import deepcopy
    import types
    b=x['budget']
    assert (b['block_max'],b['episode_max'])==(6,18)
    def msg(b):
        return (f"每段最多6次，整局最多18次。本段第{b['block_call']}次，整局第{b['episode_call']}次，本次后本段还可审{b['remaining_here']}次。"
                "accept 执行当前稿。original 执行本段未编辑的原稿，style=keep，edits 为空。edit 重画，最后一次直接执行修改结果。"
                "若新稿破坏原先可行的抓取或只是在放大无效修改，可回退原稿。无需耗尽预算。"
                "位置未指定腕姿时可稍调腕姿。先评估变化是否有效，再决定继续。")
    reviewlimit187.decision=msg
    globals2=dict(relay.__dict__,schema=deepcopy(relay.schema))
    globals2['schema']['properties']['decision']['enum'].append('original')
    call=types.FunctionType(relay.ask.__code__,globals2)
    x['plan']+='\n'+hint(t)
    ans=call(x,folder,t)
    if ans['decision']=='original':ans.update(decision='accept',original=True,edits=[],style='keep')
    if ans['decision']=='accept':ans.update(edits=[],style='keep')
    return ans
def send(w,marker,file,prefix,side,mode):
    t,s,h=marker.fullmatch(file).groups()
    folder=DEST/f'{t}-{s}'/h
    folder.mkdir(exist_ok=True,parents=True)
    record=folder/'result.json'
    if record.exists():
        response=json.loads(record.read_bytes())
    else:
        raw=relay.get(w,prefix+file)
        assert hashlib.sha256(raw).hexdigest()==h
        x=json.loads(raw)
        if x['kind']=='contact188':
            response=review(x,folder,int(t))
            response.update(input_sha=h)
        else:
            c=x['scene']
            assert x['kind']=='native188' and (c['t'],c['s'])==(int(t),int(s))
            assert len(x['obs']['images'])==3 and len(x['trace'])<=14
            ans,stats=planner(c,folder)(x['obs'],x['trace'],True)
            response=dict(input_sha=h,answer=ans,stats=stats)
        relay.put(record,response)
    assert response['input_sha']==h
    relay.transmit(w,prefix+file[:-5]+'answer',response)
    print(t,s,h[:8],response.get('decision','native'),flush=True)
def main():
    DEST.mkdir(exist_ok=True)
    if sys.argv[1:]==['check']:
        for t,j in enumerate([700,800,700,800,500]):planner(dict(t=t,text='check',limit=j),DEST)
        print(dr.MODEL,'5 native planner contracts OK')
        return
    assert sys.argv[1:]==['standby']
    with (DEST/'pc.lock').open('a+b')as f:
        f.seek(0)
        try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:return
        os.environ['GAR187_REVIEWS']='16'
        relay.EXCHANGE='pure188'
        relay.send_one=send
        while not (DEST/'stop').exists():
            try:
                wire=relay.SingleChannel()
                def check(s):return set(s.listdir(relay.REMOTE+'v2/pure188/'))
                while not (DEST/'stop').exists():
                    files=wire.transfer(check)
                    if 'done' in files:return
                    if 'ready' in files:
                        print('serving native evaluations',flush=True)
                        return relay.serve('pi','v2',wire)
                    time.sleep(120)
            except Exception as e:
                print(type(e).__name__,flush=True)
                time.sleep(60)
if __name__=='__main__':main()
