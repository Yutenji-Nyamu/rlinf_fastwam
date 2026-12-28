"""One isolated validation under the already held queue lock. Never execute the generated program."""
from pathlib import Path
import os,sys,json,time,subprocess
M=Path(__file__).resolve().parent
H=M.parent/'handoff182'
X=H/'x185'
sys.path.insert(0,str(M/'five182'))
import eval182 as ev
import agent_replay185 as ar

def main():
    rows=list(ar.cases())
    edits=[r for k,r in rows if k=='edit']
    print('real original edits',len(edits),flush=True)
    keys={(r['model'],r['key'])for r in edits}
    try:
        subprocess.run([sys.executable,'-Bu',M/'agent_decode185.py'],cwd=M,
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)
        extras=[r for k,r in ar.cases(compatible=True) if k=='edit'
                    and (r['model'],r['key'])not in keys]
        edits.extend(extras)
        print('compatible only',len(extras),flush=True)
    except Exception as e:
        print('strict results only',repr(e)[:160],flush=True)
    extra=[r for k,r in ar.cases(compact=True) if k=='edit']
    for r in extra:r['compact']=True
    print('compact PEAR',len(extra),flush=True)
    edits.extend(extra)
    if 'check' in sys.argv:
        assert ev.revision(ar.CK)==ar.REV
        return
    owner=ev.read(M/'five182/foreground.json')
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='5,6'
    assert owner['pid']==int(os.environ['X185_KEEPER']) and owner['name']=='x185_train'
    assert ev.read(ev.Q)['pid']==owner['pid'] and ev.read(ev.Q)['cards']==[5,6]
    assert ev.read(X/'run/latest.json')['step']==500
    assert not (H/'pi185/ready.json').exists()
    assert (ar.C/'blind185-geometry/summary.json').exists()
    if not edits:return
    assert ev.revision(ar.CK)==ar.REV
    dest=H/'pi185'/('review-replay-'+str(time.time_ns()))
    with ev.servers(dest,ar.CK,ar.REV,12):
        # Use the same client-side normalization and request generation as the original trial.
        sys.path[:0]=[str(ev.E),str(ev.B/'rpent'),str(ev.B/'inference')]
        from bind174 import contract
        from robots.robotwin.pi05 import Pi05VLAClient
        from rpent.utils.rpc.http_rpc import HttpRpcClient
        contract()
        clients=[]
        for port in (58205,58206):
            client=Pi05VLAClient(HttpRpcClient(f'http://127.0.0.1:{port}'))
            client.validate_contract()
            clients.append(client)
        start=time.monotonic()
        done=[]
        for i,case in enumerate(edits):
            if time.monotonic()-start>95:break
            try:
                source='strict' if (case['model'],case['key'])in keys else 'split'
                if case.get('compact'):source='compact'
                row=ar.replay(clients[i%2],case,dest/source)
                done.append(dict(source=source,**{k:row[k]for k in ['model','seed','start','original_max_error','goals']}))
                print('replayed',case['model'],case['seed'],case['start'],flush=True)
            except ValueError as e:
                print('unmatched input or output',str(e)[:160],flush=True)
        ev.save(dest/'results.json',dict(expected=len(edits),paired=len(done),rows=done))
    ev.idle()

if __name__=='__main__':main()
