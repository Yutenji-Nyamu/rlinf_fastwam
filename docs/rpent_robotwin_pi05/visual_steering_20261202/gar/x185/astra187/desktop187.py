"""Local official Codex client. Fixed supervisor. Keep packets and edits local, with atomic receipts."""
from pathlib import Path
import hashlib,json,sys,time,os,subprocess
ROOT=Path(__file__).resolve().parents[6]
PRIVATE=ROOT/'exports/visual-steering-1202/private'
sys.path[:0]=[str(PRIVATE),str(Path(__file__).resolve().parent.parent)]
from rpent186_spool import Wire,ROOT as SERVER
from rpent186_pc import MODEL
import co_model186 as co
REMOTE=SERVER.split('results/')[0]+'size-ranking-1207/cabinet-priority/gar117/handoff182/astra187/'
CACHE=PRIVATE/'astra187'
advice="""World x right, y forward, z up. Each row gives slot, left and right [xyz metres, pitch, yaw, roll degrees, opening fraction, u, v]. Assess only this draft against the task. Accept a plausible segment making progress. Another segment can follow. If a specific error is likely, ask for 1 to 4 sparse targets, at slot 1 through 160 from the current observation. Choose either absolute xyz of the finger-pad center or opening from 0 (closed) to 1 (open). Fill unused numbers with zeros. Each set of edits replaces all old ones. Check approach, pickup, retention and release. If an edit has worked, accept. Use an empty edits array on accept. Give a short observable reason in Chinese. Never use external tools or execute code."""
rules=[
"Leave the object inside the drawer. Check height over the lip and finger release before withdrawing. A commanded O crossing below 0.9 over the deposit point may need an opening=1 target there. Do not chase a new O crossing if the original correction is working.",
"Transfer the block from left to right. Check the receiving grip before the giver releases.",
"Place the can in the basket, then lift the basket by its handle.",
"Place both cans in the plastic box. Check clearance before releasing each can.",
"One hand holds the scanner while the other presents the object. Check relative alignment and avoid dropping either object."]
def put(p,v):
    tmp=p.with_suffix('.part');tmp.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False),encoding='utf8');tmp.replace(p)
def get(w,file):
    return w.transfer(lambda s:w.read(s,REMOTE+file))
def review(w,meta):
    t,seed,side=meta['t'],meta['seed'],meta['policy']
    key=f'{t}-{seed}-{side}'
    root=CACHE/key
    root.mkdir(parents=True,exist_ok=True)
    co.advice=advice+'\n'+rules[t]
    stamp=hashlib.sha256((co.COMMON if hasattr(co,'COMMON')else co.advice).encode()).hexdigest()
    receipts=[]
    for j,info in enumerate(meta['frames']):
        folder=root/str(j)
        file=folder/'decision.json'
        if file.exists():
            a=json.loads(file.read_bytes());assert a['input_sha']==info['sha256'] and a['prompt_sha']==stamp
        else:
            data=get(w,f'packets/{key}/view-{j}.json')
            assert hashlib.sha256(data).hexdigest()==info['sha256']
            x=json.loads(data)
            assert set(x)=={'context','plan','images','prior','issue','version'} and len(x['images'])==4
            for retry in range(3):
                try:
                    a=co.plan(x,folder,MODEL)
                    assert (a['decision']=='accept')==(len(a['edits'])==0)
                    break
                except (RuntimeError,ValueError,AssertionError,subprocess.TimeoutExpired)as exc:
                    print('retry',key,j,type(exc).__name__,flush=True)
                    if retry==2:raise
                    time.sleep(2)
            a.update(input_sha=info['sha256'],prompt_sha=stamp)
            put(file,a)
            print(key,j,a['decision'],a['note'],a['edits'],a['seconds'],flush=True)
        receipts.append(a)
        if a['decision']=='edit' or not info['exact']:break
    status='regenerate' if receipts[-1]['decision']=='edit' else 'execute' if not meta['complete'] else 'accepted_recording'
    put(root/'review.json',dict(t=t,seed=seed,policy=side,ckpt=meta['ckpt'],status=status,decisions=receipts))
    print('completed',key,status,flush=True)
def main():
    w=Wire()
    try:
        if len(sys.argv)>1:
            batch=[json.loads(get(w,'packets/'+key+'/manifest.json')) for key in sys.argv[1:]]
        else:
            batch=json.loads(get(w,'bank.json'))
            assert len(batch)==480 and len({(u['t'],u['seed'])for u in batch})==240
        side=os.environ.get('ASTRA187_SIDE')
        assert side in (None,'x','pi')
        for item in batch:
            if side and item['policy']!=side:continue
            if (CACHE/'pause').exists():break
            review(w,item)
    finally:w.close()
if __name__=='__main__':main()
