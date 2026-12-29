"""A one-off, guarded handoff at a native panel claim boundary, sharing its idle policy servers."""
from pathlib import Path
import json, os, sys, time, signal, subprocess, traceback
from dispatch186 import guard, proc, read, save, X, M, H, N, Z
from unittest.mock import patch

T = Z/'turn186'
meta = read(T/'meta.json')
st = read(Z/'lease.json')
panel = meta['panel']
folder = N/'scores'/meta['folder']


def check():
    guard(st)
    p = proc(panel,X/'continue186.py',meta['parent'])
    assert p.stat().st_ino==meta['inode'] and 'T (stopped)' in (p/'status').read_text()
    assert (folder/'stop').exists() and not (T/'resumed').exists()


def drain():
    check()
    for k,[pid] in meta['pids'].items():
        while not (folder/(k+'.done')).exists():
            if time.time()-meta['start']>740:raise TimeoutError(k)
            time.sleep(1)
        check()
        p=proc(pid,M/'native186/native_service186.py',panel)
        assert k.encode() in (p/'cmdline').read_bytes().split(b'\0')
        # The service has acknowledged all its claims and is waiting on stdin.
        os.kill(pid,signal.SIGTERM)
    for _ in range(45):
        if all('Z (zombie)' in Path('/proc',str(pid),'status').read_text()
               for [pid] in meta['pids'].values()):break
        time.sleep(1)
    else:raise RuntimeError('waiting for release')
    save(T/'drained.json',dict(time=time.time(),completed=len(list((N/'scores/4/5').glob('*/result.json')))))


def empty():
    check()
    for _ in range(40):
        lines=subprocess.check_output(['nvidia-smi','-i','5,6','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
        pids=list(map(int,lines.split()))
        if len(pids)==2:
            for pid in pids:
                p=proc(pid,M/'native186/native_service186.py',panel)
                assert b'policy' in (p/'cmdline').read_bytes().split(b'\0')
            return
        time.sleep(1)
    raise RuntimeError('non-policy GPU context')


def probes():
    import job186 as j
    import hashlib
    assert all(hashlib.sha256((X/k).read_bytes()).hexdigest()==sha for k,sha in read(Z/'ready.json').items())
    os.environ.update(CUDA_VISIBLE_DEVICES='5,6',HF_HUB_OFFLINE='1',X185_PREFIX=st['slot'],
                      X185_KEEPER=str(st['owner']),X185_INODE=str(st['ino']),X186_EXTERNAL_PIN='1',
                      GAR185_HOME=str(H),GAR185_LABELS=str(Path('/data2')/Path.home().name/'gar183/omni185-fp16'))
    with patch.object(j.s,'idle',empty):
        a=j.run('probe','off')
        b=j.run('probe','prefetch')
        choice=j.compare(a,b)
        if choice['loader']=='off':save(Z/'probe.json',a)
        save(Z/'choice.json',choice)
        print('choice',choice,flush=True)
        empty()
        if (X/'gradcheck186.py').is_file():
            subprocess.run([sys.executable,'-Bu',X/'gradcheck186.py'],check=True,cwd=X)
            empty()


def full():
    empty()
    sys.path.insert(0,str(M/'native186'))
    import native_panel186 as n
    w=n.w
    os.environ['NATIVE186_SOCKET']=meta['slot']
    assert all((Path(meta['slot'])/str(c)).is_socket()for c in (5,6))
    t=4
    seeds=[z[0]for z in n.PANEL_DOC['tasks'][t]['cases']]
    out=N/'scores'
    left,rr=w.receipts(out,t,[5],seeds,n.REV,n.mid.bank(t))
    assert 0<len(left)<=24
    # Extra lanes repeat completed seeds in a separate directory; never overwrite a receipt.
    again=sorted(rr,key=lambda r:r['steps'])[:24-len(left)]
    routes=[dict(out=str(d),revision=n.REV,offset=0) for d in (out,T/'check')]
    jobs=[(s,[(0,5)]) for s,_ in left]+[(r['seed'],[(1,5)]) for r in again]
    assert len(jobs)==24 and len(set(s for s,_ in jobs))==24
    pool=w.Resident()
    raw=w.launch
    def launch(client,cmd,cfg,log):
        assert client and cmd[2].name=='rollout182.py'
        cmd[2]=n.SERVICE
        return raw(client,cmd,n.client_env(cfg),log)
    def note(dst,stage,**kw):save(T/'live.json',dict(stage=stage,at=time.time(),**kw))
    print('24 rendering',len(left),len(again),flush=True)
    try:
        with patch.object(w,'launch',launch),patch.object(w,'note',note):
            path=w.wave(out,pool,t,jobs,24,routes)
        rows=[json.loads(s)for s in (path/'resources.jsonl').read_text().splitlines()]
        other=[]
        for old in again:
            receipt=T/'check/4/5'/str(old['seed'])/'result.json'
            if not receipt.exists():
                other.append(dict(seed=old['seed'],match=None,missing=True))
                continue
            r=read(receipt)
            other.append(dict(seed=old['seed'],match=all(r.get(k)==old[k]for k in ('success','steps','stable','hashes'))))
        save(T/'render.json',dict(lanes=24,time=time.time(),again=other,status=read(path/'current.json'),
                     peak=[max(r['gpu'][i][1]for r in rows)for i in range(2)]))
    finally:pool.release()


if __name__=='__main__':
    check()
    (T/'controller').write_text(str(os.getpid()))
    try:
        drain()
        try:probes()
        except Exception:traceback.print_exc()
        full()
    finally:
        check()
        os.kill(panel,signal.SIGCONT)
        (T/'resumed').write_text(str(time.time()))
        (T/'closed').touch()
