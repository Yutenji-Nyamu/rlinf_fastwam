"""Protect the next pi187 write. Only sealed, verified historical files are eligible."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import relief196 as base
from relief196 import A, R, HOME, GiB, old, require, exact, digest

DATA = Path('/data') / HOME.name
JOB = DATA / 'models/cabinet-clean-192/gar187-five'
ROOT = DATA / 'results/pi05-policy-eval'
OUT = R / 'october197'
LIST = A / 'storage-review-197.json'
HOLD = R / 'hold.relief196'
read = old.s.read


def provision():
    """Measure once, from the previous complete panel and the ongoing native suite."""
    def used(p):
        return sum(f.stat().st_blocks * 512 for f in p.rglob('*') if f.is_file() and not f.is_symlink())
    mid = A/'mid100'
    native = A/'pure188'
    rpc = A.parent/'astra187/v2'
    panel = used(mid) + used(rpc/'serial187/ten-mid-gar187-five-100000')
    episodes = [used(f.parent) for f in native.glob('*/result.json')]
    need = max(episodes) + used(rpc/'pure188') // len(episodes)
    require(read(mid/'done.json')['physics'] == 864 and len(episodes) >= 84 and panel > 2*GiB)
    return dict(panel=panel, per_native=need, measured=len(episodes))


def freeze():
    require(ROOT.resolve(strict=True)==ROOT and OUT.resolve(strict=True)==OUT)
    live = read(OUT/'live.json')
    private = read(OUT/'private.json')
    gap = read(OUT/'gap.json')
    require(private['private'] and private['readback'] and private['gap']==digest(OUT/'gap.json'))
    require(private['files'] == sum(map(len, gap.values())) and len(live)==26)
    parts, files, changed = {}, {}, {}
    for i in range(1,26):
        name = f'policy-{i:03}'
        path = OUT/(name+'.json')
        row = read(path)
        require(row['key']==f'robotwin/policy/{name}.zip' and live[row['key']]==row['zip'])
        require(not files.keys() & row['files'].keys())
        files.update(row['files'])
        changed.update({k:row['files'][k] for k in row['changed']})
        parts[path.name]=digest(path)
    require(gap['changed']==changed and not files.keys() & gap['missing'].keys())
    files.update(gap['missing'])
    require(len(files)==127234 and all(not Path(k).is_absolute() and '..' not in Path(k).parts
            and exact(ROOT/k)==v[0] for k,v in files.items()))
    require(not old.s.busy([dict(root=str(ROOT), files={k:v[0] for k,v in files.items()})]))
    parts['gap.json']=private['gap']
    scope = dict(root=exact_dir(ROOT), parts=parts, private=digest(OUT/'private.json'),
                 public=digest(OUT/'live.json'), previous=digest(base.LIST), load=provision(),
                 files=len(files), bytes=sum(v[0][4]*512 for v in files.values()))
    if LIST.exists():
        require(scope==read(LIST))
    else:
        with LIST.open('x') as fp:
            json.dump(scope, fp, sort_keys=True)
    return dict(seal=digest(LIST), load=scope['load'], files=len(files), bytes=scope['bytes'])


def exact_dir(path):
    require(path.resolve(strict=True)==path and path.stat().st_uid==os.getuid())
    return [path.stat().st_dev, path.stat().st_ino]


def reserve(stage, full, written, panel, native, pending=0, before_mid=False):
    if stage == 'pi187_wait':
        return max(old.s.MIN_DATA, full + GiB)
    if stage == 'pi187_train':
        return max(0,full-written) + GiB + (panel if before_mid else 0)
    if stage == 'pi187_mid150':
        return max(0,panel-written) + GiB
    if stage == 'pi187_astra_native240' and pending:
        return min(16, pending) * native + GiB
    return 0


def target(fg, load):
    stage = fg['name']
    if stage not in ('pi187_train','pi187_wait','pi187_mid150','pi187_astra_native240'):
        return 0
    ck = JOB/'checkpoints'
    latest=read(JOB/'retention118.json')['latest']
    full=read(ck/f'global_step_{latest}/size_complete.json')
    require(full['step']==latest and full['stage']==JOB.name and full['bytes']>0)
    pending = written = 0
    if stage=='pi187_train':
        nxt=ck/f'global_step_{latest+500}'
        if nxt.is_dir():
            written=sum(f.stat().st_blocks*512 for f in nxt.rglob('*.pt') if f.is_file() and not f.is_symlink())
    elif stage=='pi187_mid150':
        pin=A/'mid150/pinned/global_step_150000/actor/model_state_dict/full_weights.pt'
        if pin.is_file():
            written=pin.stat().st_size
    elif stage=='pi187_astra_native240':
        pending=max(0,240-len(list((A/'pure188').glob('*/result.json'))))
    return reserve(stage, full['bytes'], written, load['panel'], load['per_native'], pending,
                   latest==149500 and fg.get('to')==150000 and not (A/'mid150/done.json').exists())


def request(owner, load):
    if HOLD.exists() or (old.A/'hold.space185').exists():
        return
    fg=read(old.A/'foreground.json')
    if fg['name'] in ('pi187_mid150','pi187_astra_native240'):
        q=read(old.s.S/'queue.json')
        if not (old.e.current(owner) and q['pid']==owner[0] and q['cards']==[5,6] and
                q['stage']=='gar182_'+fg['name'] and q['order']==read(old.A/'priority.json')['schedule']
                and (old.A.parent/'multi181/pause').is_file() and not any(old.A.glob('hold.*'))
                and not (old.A/'pause').exists()):
            return
    elif fg['name'] not in ('pi187_train','pi187_wait') or not old.matches(owner):
        return
    limit=target(fg,load)
    if limit and shutil.disk_usage(DATA).free < limit:
        return ('data',limit,owner[0],fg['time'])
    if limit and fg['name'] in ('pi187_train','pi187_wait') and shutil.disk_usage(HOME).free<GiB:
        return ('home',GiB,owner[0],fg['time'])


def release_history(scope, needed):
    require(exact_dir(ROOT)==scope['root'] and digest(OUT/'private.json')==scope['private']
            and digest(OUT/'live.json')==scope['public'])
    for part in sorted(scope['parts'], key=lambda k:k=='gap.json'):
        sha=scope['parts'][part]
        if not needed():
            return
        path=OUT/part
        require(digest(path)==sha)
        row=read(path)
        group=row['missing'] if part=='gap.json' else row['files']
        if not any((ROOT/name).exists() for name in group):
            continue
        if old.s.busy([dict(root=str(ROOT), files={n:v[0] for n,v in group.items()})]):
            return
        freed = count = 0
        for name,(ident,h) in sorted(group.items(),key=lambda kv:-kv[1][0][4]):
            path=ROOT/name
            if not path.is_file() or exact(path)!=ident:
                continue
            if not needed():
                break
            if digest(path)!=h or exact(path)!=ident or not needed():
                continue
            path.unlink()
            freed+=ident[4]*512
            count+=1
        print(time.time(),'policy',part,count,freed,flush=True)


def serve(scope, rows, owner, key, seal):
    def needed():
        return request(owner,scope['load'])==key
    with (old.A/'scratch182.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(digest(LIST)==seal and digest(base.LIST)==scope['previous'])
        if not needed():
            return
        if key[0]=='home':
            base.free_one(base.RESTORE,'restore',rows,needed)
            base.clean_uv(rows,needed)
        elif key[0]=='data':
            base.free_one(base.BUILD,'build',rows,needed)
            if needed():
                release_history(scope,needed)


def main():
    os.umask(0o077)
    if sys.argv[1:]==['mark']:
        print(freeze())
        return
    mode,seal=sys.argv[1:]
    require(mode in ('watch','check') and digest(LIST)==seal)
    scope=read(LIST)
    require(digest(base.LIST)==scope['previous'])
    rows=read(base.LIST)
    base.guard187.enable()
    owner=old.leader()
    print(time.time(),os.getpid(),mode,seal,base.report(rows),scope['files'],
          'data_need',target(read(old.A/'foreground.json'),scope['load']),
          'request',request(owner,scope['load']),flush=True)
    if mode=='check':
        return
    with (R/'relief196.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not HOLD.exists() and not (old.A/'hold.space185').exists():
            try:
                if read(old.A/'foreground.json')['name']=='research_done':
                    return
                owner=old.leader()
                key=request(owner,scope['load'])
                if key:
                    serve(scope,rows,owner,key,seal)
            except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
                print(time.time(),type(exc).__name__,flush=True)
            time.sleep(20)


if __name__=='__main__':
    main()
