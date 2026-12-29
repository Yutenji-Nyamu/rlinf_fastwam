"""GAR 185 final panel. Reuse the 182 launchers, numerical checks and stratified lists.
Run from five182. No midterm. The optional expansion reuses all valid per-seed receipts.
"""
import concurrent.futures
import hashlib
import os
import sys
from pathlib import Path
from unittest.mock import patch
import switch128 as s
import eval182 as ev
import half182 as mid
from size_official_cohort import read, save

A, H = s.A, s.H
P = H/'pi185'
OUT = P/'final'
JOB = ev.JOBS/'gar185-five'


def check():
    assert ev.CARDS == (5,6) and ev.schedule('joint') == (24,16)
    assert set(read(A/'branch-pass.json')['allow']) == {1,2,3,4}
    assert hashlib.sha256((ev.E/'eval142clock.npz').read_bytes()).hexdigest() == (
        '3b9a483b2fb90b37d6c879fc71b4fbc5f7ec4ad1b1e4c9cc34e02e44a4630f40')
    cases = read(H/'joint/follow/cases.json')
    assert (cases['groups'],cases['outputs']) == (778,3215)
    assert len(ev.TASKS) == len(mid.PANEL) == 5
    panels = []
    for t, task in enumerate(ev.TASKS):
        b = mid.bank(t)
        first = mid.PANEL[t]['seeds']
        with mid.match(t, ev.D/'tasks'/task/'bank.json'):
            order = ev.read(ev.D/'tasks'/task/'bank.json')['seeds']
        assert order[:48] == first and len(order) == len(set(order)) == 192
        assert set(order) == set(b['seeds'])
        panels.append(dict(task=task,sha256=b['sha256'],first=first,extra=order[48:]))
    return panels


def candidates():
    done = read(P/'production/done.json')
    meta = read(JOB/'retention118.json')
    steps = meta['evaluation']
    assert done['steps'] == meta['latest'] == 125000 and done['evaluation'] == steps
    assert len(set(steps)) == len(steps) == 3 and steps[::2] == [125000,112500]
    for k in steps:
        folder = model(k)
        assert read(folder/'size_policy.json')['step'] == k
        assert (folder/'actor/model_state_dict/full_weights.pt').stat().st_size > 0
    return steps


def model(k):
    return JOB/'checkpoints'/f'global_step_{k}'


def follow(steps):
    import follow182 as f
    out = OUT/'follow'
    out.mkdir(parents=True,exist_ok=True)
    save(out/'cases.json',read(H/'joint/follow/cases.json'))
    def one(k):
        dst = out/f'{k}.json'
        if not dst.exists() or not dst.with_suffix('.npz').exists():
            f.launch(model(k),dst,'joint')
        row = read(dst)
        assert row['step'] == model(k).name and row['model'] == JOB.name
        assert (row['groups'],row['probes']) == (778,3215)
    free = int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])
    with concurrent.futures.ThreadPoolExecutor(3 if free >= 192*2**20 else 1) as pool:
        list(pool.map(one,steps))
    save(out/'done.json',dict(checkpoints=steps,groups=778,outputs_per_ckpt=3215))


def scores(steps, revisions, size, root=OUT/'normal'):
    # Ties are reported and the latest tied step is used for the style comparison.
    rows = []
    for k in steps:
        results = []
        for t in range(5):
            bank = mid.bank(t)
            seeds = mid.PANEL[t]['seeds'] if size == 48 else bank['seeds']
            todo, rs = ev.receipts(root/str(k),t,[5],seeds,revisions[k],bank)
            assert not todo and len(rs) == size
            results.append(sum(bool(r['success']) for r in rs))
        rows.append(dict(step=k,by_task=results,success=sum(results)))
    best = max(r['success'] for r in rows)
    leaders = [r['step'] for r in rows if r['success']==best]
    return dict(per_task=size,rows=rows,leaders=leaders,selected=max(leaders))


def evaluate(size):
    assert size in (48,192)
    panels = check()
    steps = candidates()
    OUT.mkdir(exist_ok=True)
    save(OUT/'panels.json',panels)
    rev = {k:ev.revision(model(k)) for k in steps}
    assert len(set(rev.values())) == 3
    lanes, multi = ev.schedule('joint')
    prior = read(H/'mid182/panel.json')
    history = [prior[task]['reactive'] for task in ev.TASKS]
    entries = [(OUT/'normal'/str(k), model(k), rev[k]) for k in steps]
    extra = [(root,digest,[5]) for root,_,digest in entries[1:]]
    with concurrent.futures.ThreadPoolExecutor(1) as executor:
        probes = executor.submit(follow,steps)
        with ev.servers(*entries[0],12,extras=entries[1:]) as pool:
            for t, task in enumerate(ev.TASKS):
                with mid.match(t,ev.D/'tasks'/task/'bank.json'):
                    ev.group(entries[0][0],t,[5],pool,multi,rev[steps[0]],size,extra,history=history[t])
        board = scores(steps,rev,size)
        k = board['selected']
        save(OUT/f'normal{size}.json',board)
        style = OUT/'styles'/str(k)
        plain = OUT/'autonomous'/str(k)
        plain.mkdir(parents=True,exist_ok=True)
        original = ev.launch
        def launch(client,cmd,cfg,log):
            if client:
                assert cmd[2] == A/'rollout182.py'
                cmd = [*cmd[:2],A/'halfroll182.py',*cmd[3:]]
            return original(client,cmd,cfg,log)
        with patch.object(ev,'launch',launch), ev.servers(style,model(k),rev[k],12) as pool:
            for t,task in enumerate(ev.TASKS):
                with mid.match(t,ev.D/'tasks'/task/'bank.json'):
                    ev.group(style,t,[6,7,8],pool,lanes,rev[k],48,[(plain,rev[k],[5])],
                             same_model=True,history=history[t])
                missing, rs = ev.receipts(plain,t,[5],panels[t]['first'],rev[k],mid.bank(t))
                assert not missing and len(rs) == 48
                for r in rs:
                    assert len(r['events']) == len(r['calls']) == (r['steps']+159)//160
                    assert not (plain/str(t)/'5'/str(r['seed'])/'reaction.jsonl').stat().st_size
        ev.idle()
        probes.result()
    save(OUT/f'done{size}.json',dict(**board,rollouts=15*size+960,probes=9645))


def preflight():
    panels = check()
    s.receipts()
    s.verify()
    # Re-read archived results through the actual scoring path if still available.
    steps = [177500,180000,200000]
    root = H/'joint/scores'
    if all((root/str(k)/'model.json').is_file() for k in steps):
        revisions = {k:read(root/str(k)/'model.json')['sha256'] for k in steps}
        result = scores(steps,revisions,48,root)
        assert [r['success'] for r in result['rows']] == [215,218,221]
        print('replayed',result,flush=True)
    print('panels',[(p['task'],len(p['first']),len(p['extra'])) for p in panels],flush=True)


def await_final():
    import fcntl,time,traceback
    with (P/'panel.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        q = read(A/'foreground.json')
        old = q['pid']
        proc = Path('/proc')/str(old)
        assert q['name'] in ('pi185_train','pi185_wait') and proc.stat().st_uid==os.getuid()
        assert os.fsencode(A/'start185.py') in (proc/'cmdline').read_bytes().split(b'\0')
        ino = proc.stat().st_ino
        def unchanged():
            return (proc.exists() and proc.stat().st_ino==ino and
                    read(A/'foreground.json')['pid']==old and not (P/'cancel-panel').exists())
        def report(state,**more):
            data = dict(state=state,pid=os.getpid(),owner=old,at=time.time(),**more)
            save(P/'panel-state.json',data)
            print(data,flush=True)
        check()
        report('waiting_125000',size=48,rollouts=1680,probes=9645)
        # The trainer keeps its own lease. Use the existing X yield interface only after success.
        while not (P/'production/done.json').is_file():
            if not unchanged() or (P/'production-error.json').exists():
                report('owner_changed_or_cancelled')
                return
            time.sleep(5)
        if not unchanged():return
        steps = candidates()
        s.verify()
        s.receipts()
        assert not any(A.glob('hold.*')) and not (A/'pause').exists()
        [fd] = [z for z in (proc/'fd').iterdir() if os.readlink(z)=='/memfd:x185-prefix (deleted)']
        keeper = os.open(fd,os.O_RDONLY)
        assert os.fstat(keeper).st_size==718172*409600
        token = f'final185-{os.getpid()}'
        mark = s.Y/'request-yield'
        with mark.open('x') as f:
            f.write(token)
        report('waiting_saved_boundary',steps=steps)
        with (A/'foreground.lock').open('a+') as fg:
            fcntl.flock(fg,fcntl.LOCK_EX)
            prev = read(A/'foreground.json')
            assert prev['pid']==old and prev['name']=='x185_yielded' and mark.read_text()==token
            meta = read(s.Y/'run/latest.json')
            n = meta['step']
            assert n == prev['step'] == read(s.Y/'run/yielded.json')['step'] and n%500==0
            for k in ('step','optimizer'):
                assert (s.Y/f'run/{k}-{n:06d}.pt').stat().st_size==meta[k+'_bytes']
            os.environ.update(X185_PREFIX=f'/proc/{os.getpid()}/fd/{keeper}',
                              X185_KEEPER=str(os.getpid()),X185_INODE=str(os.fstat(keeper).st_ino))
            (A/'run182.pid').write_text(str(os.getpid()))
            save(A/'foreground.json',dict(name='handoff185',pid=os.getpid(),time=time.time()))
            mark.rename(s.Y/f'yielded-{n}-{token}')
            try:
                s.stage('pi185_final',checkpoints=steps,size=48,x_step=n)
                report('evaluating',checkpoints=steps,x_step=n)
                with s.exclusive():
                    if not (P/'cancel-panel').exists():
                        tries = 0
                        while True:
                            try:
                                evaluate(48)
                                break
                            except Exception as exc:
                                if not s.transient(1,str(exc)):raise
                                tries += 1
                                delay = min(300,30*tries)
                                report('retry',attempt=tries,delay=delay)
                                ev.idle()
                                time.sleep(delay)
                                s.owner()
                        report('completed',result=read(OUT/'done48.json'))
                    else:
                        report('cancelled')
            except Exception:
                detail = traceback.format_exc()
                print(detail,flush=True)
                report('error',detail=detail[-900:])
            # Do not hold the original queue on a scoring error.
            s.replace()


if __name__=='__main__':
    if sys.argv[1:]==['check']:
        preflight()
    elif sys.argv[1:]==['wait']:
        await_final()
    else:
        raise ValueError('check or wait')
