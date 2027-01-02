"""Guard pi187 by the next write. Hold migration; only reclaim the two legacy resume shards last."""
import fcntl
import importlib.util
import os
import signal
import sys
import time
from contextlib import ExitStack
from pathlib import Path
import relief197 as prior
from relief197 import R, A, HOME, DATA, JOB, GiB, read, digest, require, old, base
from vault198 import TREES, O, MODELS, put, dig, ident

LIST=A/'storage-review-198.json'
TIERS=HOME/'gar-maintenance/185-grpo'
OLD_SEAL='4ce79953f960fc7804fa0b29a21f44f07525eac8f04aae612a0d5adb25fe9449'
TIER_HASH='42ac444a53406502a8c6161c14b9a389b0339de4c6da74c3e4d259b2ab4f1bb9'
GROUPS=[*TREES,'weights']


def tier():
    file=TIERS/'grpo_tier185.py'
    require(file.resolve()==file and digest(file)==TIER_HASH and (TIERS/'hold').is_file())
    spec=importlib.util.spec_from_file_location('tier185',file)
    gr=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gr)
    require(gr.NAMES==('checkpoint_rank_0.pt','checkpoint_rank_1.pt') and not gr.VAULT.exists())
    return gr


def freeze():
    require(digest(prior.LIST)==OLD_SEAL)
    gr=tier()
    gr.guard()
    require(not gr.busy() and len(gr.FILES)==2)
    scope=read(prior.LIST)
    sizes={};tables={}
    for group in GROUPS:
        file=O/(group+'.json')
        rows=read(file)
        sizes[group]=[len(rows),sum(v[0][4]*512 for v in rows.values())]
        tables[group]=digest(file)
    require(sum(v[0] for v in sizes.values())==77678 and sizes['weights'][0]==6)
    scope['archives']=tables
    scope['sizes']=sizes
    scope['resume_bytes']=sum(i[-1]*512 for i in gr.EXPECTED)
    scope['october']=OLD_SEAL
    # Actual output footprints of the previous 240 autonomous, 240 reactive and 144 style runs.
    mid=A/'mid100'
    def blocks(root):
        return sum(f.stat().st_blocks*512 for f in root.rglob('*') if f.is_file() and not f.is_symlink())
    measured=[blocks(mid/x) for x in ('autonomous','reaction','styles')]
    require(min(measured)>0)
    scope['load']['terminal']=measured[0]+3*measured[1]+5*measured[2]
    if not LIST.exists():
        put(LIST,scope)
    require(read(LIST)==scope)
    return digest(LIST)


def amount(stage,full,written,load,remaining=0,last=False,terminal=False,gate=0):
    if stage=='pi187_astra_native240' and 0<remaining<=16:
        # The next segment checks MIN_DATA immediately after this last partial wave.
        return remaining*load['per_native']+max(gate,full+GiB)
    if stage=='pi187_eval':
        return load['terminal']+GiB
    if stage=='pi187_astra':
        return load['panel']+GiB
    value=prior.reserve(stage,full,written,load['panel'],load['per_native'],remaining,last)
    return value+(load['terminal'] if terminal and stage=='pi187_train' else 0)


def target(fg,load):
    stage=fg['name']
    if stage not in ('pi187_train','pi187_wait','pi187_mid150','pi187_astra_native240','pi187_eval','pi187_astra'):
        return 0
    last=read(JOB/'retention118.json')['latest']
    ck=JOB/'checkpoints'
    meta=read(ck/f'global_step_{last}/size_complete.json')
    require(meta['stage']==JOB.name and meta['step']==last and meta['bytes']>0)
    partial=remaining=0
    if stage=='pi187_train':
        if last>=fg['to']:
            return 0
        path=ck/f'global_step_{last+500}'
        partial=sum(f.stat().st_blocks*512 for f in path.rglob('*.pt') if f.is_file() and not f.is_symlink())
    elif stage=='pi187_mid150':
        pin=A/'mid150/pinned/global_step_150000/actor/model_state_dict/full_weights.pt'
        if pin.is_file():
            partial=pin.stat().st_size
    elif stage=='pi187_astra_native240':
        remaining=max(0,240-len(list((A/'pure188').glob('*/result.json'))))
    return amount(stage,meta['bytes'],partial,load,remaining,
                  last==149500 and fg.get('to')==150000 and not (A/'mid150/done.json').exists(),
                  last==199500 and fg.get('to')==200000,old.s.MIN_DATA)


def request(owner,load):
    if prior.HOLD.exists() or (old.A/'hold.space185').exists():
        return
    fg=read(old.A/'foreground.json')
    if fg['name'] in ('pi187_eval','pi187_astra'):
        q=read(old.s.S/'queue.json')
        if not (old.e.current(owner) and q['pid']==owner[0] and q['cards']==[5,6]
                and q['stage']=='gar182_'+fg['name'] and q['order']==read(old.A/'priority.json')['schedule']
                and (old.A.parent/'multi181/pause').is_file() and not any(old.A.glob('hold.*'))
                and not (old.A/'pause').exists()):
            return
        size=target(fg,load)
        if size and prior.shutil.disk_usage(DATA).free<size:
            return ('data',size,owner[0],fg['time'])
        return
    return inherited(owner,load)


def grpo(needed):
    if not needed():
        return
    gr=tier()
    if not any(f.exists() for f in gr.FILES):
        return
    with (TIERS/'guard.lock').open('a') as lock, ExitStack() as stack:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gr.guard()
        if gr.busy() or not needed():
            return
        for path,signature in zip(gr.FILES,gr.EXPECTED):
            stack.enter_context(gr.exclusive(path,signature))
        gr.guard()
        if not needed() or gr.busy() or not (TIERS/'hold').is_file():
            return
        # Both shards form one resume state. Never touch actor/model_state_dict or registered links.
        for f in gr.FILES:
            f.unlink()
        gr.sync(gr.SRC)
        gr.immutable()
        print(time.time(),'cp140-resume-only',2,flush=True)


def entries(group,records):
    if group!='weights':
        root=TREES[group]
        for key,(stamp,h,_) in sorted(records.items(),key=lambda v:-v[1][0][4]):
            require(key.endswith('.npz') and not Path(key).is_absolute() and '..' not in Path(key).parts)
            yield root,key,stamp,h
    else:
        for key,(stamp,h) in sorted(records.items(),key=lambda v:v[0].split('/')[1]):
            run,step=key.split('/')
            require(run in ('gar143-one','gar149a-one','gar152-one') and step in ('30000','45000'))
            require(read(MODELS/run/'retention118.json')['latest']>int(step))
            yield MODELS/run/'checkpoints'/('global_step_'+step),'actor/model_state_dict/full_weights.pt',stamp,h


def ready(scope,kind):
    marker=O/(kind+'-ready.json')
    if not marker.is_file():
        return False
    info=read(marker)
    names=GROUPS[:-1] if kind=='data' else ['weights']
    return (info['inventories']=={k:scope['archives'][k] for k in names}
            and info['verified']==digest(O/(kind+'-verified.json')))


def release(group,scope,needed):
    file=O/(group+'.json')
    require(digest(file)==scope['archives'][group])
    items=list(entries(group,read(file)))
    indexes={}
    for root,name,stamp,h in items:
        indexes.setdefault(root,{})[name]=stamp
    used=old.s.busy([dict(root=str(p),files=d) for p,d in indexes.items()])
    count=freed=0
    for root,name,stamp,h in items:
        if str(root) in used:
            continue
        f=root/name
        if not f.is_file() or f.is_symlink() or f.stat().st_nlink!=1 or ident(f)!=stamp:
            continue
        if not needed():
            break
        if dig(f)!=h or ident(f)!=stamp or not needed():
            continue
        if group=='weights' and old.s.busy([dict(root=str(root),files={name:stamp})]):
            continue
        if ident(f)!=stamp or not needed():
            break
        f.unlink()
        count+=1
        freed+=stamp[-1]*512
    if count:
        print(time.time(),group,count,freed,flush=True)


def serve(scope,rows,owner,key,seal):
    require(scope['october']==OLD_SEAL==digest(A/'storage-review-197.json'))
    earlier(scope,rows,owner,key,seal)
    if key[0]!='data':
        return
    def needed():
        return request(owner,scope['load'])==key
    if not needed():
        return
    with (old.A/'scratch182.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(digest(LIST)==seal and digest(base.LIST)==scope['previous'])
        for group in GROUPS:
            if not needed():
                return
            if ready(scope,'model' if group=='weights' else 'data'):
                release(group,scope,needed)
        grpo(needed)


inherited=prior.request
earlier=prior.serve

if __name__=='__main__':
    if sys.argv[1:]==['mark']:
        print(freeze())
    else:
        signal.signal(signal.SIGIO,signal.SIG_IGN)
        prior.target,prior.request,prior.serve,prior.LIST=target,request,serve,LIST
        prior.main()
